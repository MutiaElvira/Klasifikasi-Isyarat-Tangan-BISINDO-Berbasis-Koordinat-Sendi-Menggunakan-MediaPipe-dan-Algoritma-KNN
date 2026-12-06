"""Skrip demo real-time klasifikasi isyarat tangan BISINDO melalui webcam."""

import argparse
from collections import Counter, deque
import csv
from datetime import datetime
from pathlib import Path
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
    parser.add_argument(
        "--log",
        type=str,
        default="output/realtime_log.csv",
        help="Berkas CSV log hasil demo real-time (default: output/realtime_log.csv).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Nonaktifkan penyimpanan log CSV saat demo berjalan.",
    )
    return parser.parse_args()


def predict_with_distance(model, feat_2d):
    """Mengembalikan label tebakan dan jarak ke tetangga terdekat."""
    pred_label = model.predict(feat_2d)[0]
    nearest_dist = None
    if hasattr(model, "named_steps") and "knn" in model.named_steps:
        x_transformed = (
            model.named_steps["scaler"].transform(feat_2d)
            if "scaler" in model.named_steps
            else feat_2d
        )
        dists, _ = model.named_steps["knn"].kneighbors(x_transformed, n_neighbors=1)
        nearest_dist = float(dists[0][0])
    return pred_label, nearest_dist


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
    frame_idx = 0
    logged_counts = Counter()

    log_file = None
    csv_writer = None
    log_path = None if args.no_log else Path(args.log)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow(
            [
                "timestamp",
                "frame",
                "num_hands",
                "pred_frame",
                "pred_voting",
                "vote_ratio",
                "nearest_distance",
                "fps",
            ]
        )

    print("Demo real-time dimulai. Tekan 'q' untuk keluar.")
    if log_path is not None:
        print(f"Log hasil real-time dicatat ke: {log_path}")

    try:
        with create_hands(static_image_mode=False, max_num_hands=2) as hands:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Gagal membaca frame dari webcam.")
                    break

                frame_idx += 1
                # Frame TIDAK di-flip agar sama persis dengan saat pengambilan dataset
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)

                detected = results.multi_hand_landmarks or []
                num_hands = len(detected)
                pred_text = "Tidak ada tangan"
                pred_label = "-"
                top_label = "-"
                vote_ratio = f"0/{args.window}"
                nearest_dist = None

                if detected:
                    # Gambar titik dan sambungan landmark pada frame tampilan
                    for hand_landmarks in detected:
                        mp_drawing.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                        )

                    features = extract_features(detected)
                    if features is not None:
                        pred_label, nearest_dist = predict_with_distance(
                            model, features.reshape(1, -1)
                        )
                        prediction_history.append(pred_label)

                        # Voting mayoritas dari 7 frame terakhir
                        top_label, top_count = Counter(prediction_history).most_common(1)[0]
                        vote_ratio = f"{top_count}/{args.window}"
                        pred_text = f"{top_label} ({vote_ratio})"
                        logged_counts[top_label] += 1
                else:
                    prediction_history.clear()

                # Hitung FPS per frame
                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                            frame_idx,
                            num_hands,
                            pred_label,
                            top_label,
                            vote_ratio,
                            f"{nearest_dist:.4f}" if nearest_dist is not None else "",
                            f"{fps:.1f}",
                        ]
                    )

                cv2.putText(
                    frame,
                    f"Prediksi: {pred_text}",
                    (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )
                log_badge = "LOG CSV: ON" if log_path is not None else "LOG CSV: OFF"
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f} | {log_badge}",
                    (15, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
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
    finally:
        if log_file is not None:
            log_file.close()
        cap.release()
        cv2.destroyAllWindows()

    if log_path is not None:
        print(f"Log selesai: {frame_idx} frame disimpan ke {log_path}")
        if logged_counts:
            summary = ", ".join(f"{k}: {v}" for k, v in logged_counts.most_common())
            print(f"Ringkasan prediksi (frame): {summary}")


if __name__ == "__main__":
    main()
