"""Skrip demo real-time klasifikasi isyarat tangan BISINDO melalui webcam."""

import argparse
from collections import Counter, deque
import time
import cv2
import joblib
import mediapipe as mp

from features import create_hands, extract_features


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Demo real-time klasifikasi BISINDO menggunakan webcam."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="output/knn_bisindo.joblib",
        help="Berkas model KNN joblib (default: output/knn_bisindo.joblib).",
    )
    parser.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Indeks kamera webcam OpenCV (default: 0).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=7,
        help="Jumlah frame terakhir untuk voting mayoritas (default: 7).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka webcam pada indeks {args.cam}.")

    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands

    # Buffer riwayat prediksi untuk smoothing voting mayoritas
    prediction_history = deque(maxlen=args.window)
    prev_time = time.time()

    print("Demo real-time dimulai. Tekan 'q' untuk keluar.")

    with create_hands(static_image_mode=False, max_num_hands=2) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Gagal membaca frame dari webcam.")
                break

            # Frame TIDAK di-flip agar sama persis dengan saat pengambilan dataset
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            pred_text = "Tidak ada tangan"
            if results.multi_hand_landmarks:
                # Gambar titik dan sambungan landmark pada frame tampilan
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

                features = extract_features(results.multi_hand_landmarks)
                if features is not None:
                    pred_label = model.predict(features.reshape(1, -1))[0]
                    prediction_history.append(pred_label)

                    # Voting mayoritas dari 7 frame terakhir
                    top_label, top_count = Counter(prediction_history).most_common(1)[0]
                    pred_text = f"{top_label} ({top_count}/{args.window})"
            else:
                prediction_history.clear()

            # Hitung FPS per frame
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            cv2.putText(
                frame,
                f"Prediksi: {pred_text}",
                (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Tekan [q] untuk keluar",
                (15, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Demo Real-Time BISINDO (KNN)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
