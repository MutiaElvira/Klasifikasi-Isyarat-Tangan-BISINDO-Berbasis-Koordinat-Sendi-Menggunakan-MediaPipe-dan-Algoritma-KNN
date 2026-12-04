"""Skrip pengambilan dataset gambar isyarat tangan BISINDO melalui webcam."""

import argparse
from datetime import datetime
from pathlib import Path
import time
import cv2

from features import CLASSES, ONE_HAND_CLASSES, TWO_HAND_CLASSES, create_hands


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Ambil foto dataset BISINDO lewat webcam."
    )
    parser.add_argument(
        "--label",
        required=True,
        type=str,
        help=f"Huruf kelas target ({', '.join(CLASSES)}).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=180,
        help="Jumlah target foto yang disimpan (default: 180).",
    )
    parser.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Indeks kamera webcam OpenCV (default: 0).",
    )
    return parser.parse_args()


def count_existing_jpg(folder: Path) -> int:
    """Menghitung jumlah foto .jpg yang sudah ada di folder kelas."""
    return len(list(folder.glob("*.jpg")))


def save_frame(frame, output_dir: Path, label: str) -> Path:
    """Menyimpan frame asli (tanpa flip dan tanpa overlay) ke file .jpg."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filepath = output_dir / f"{label}_{timestamp}.jpg"
    cv2.imwrite(str(filepath), frame)
    return filepath


def main() -> None:
    args = parse_args()
    label = args.label.strip().upper()
    if label not in CLASSES:
        raise ValueError(
            f"Label '{label}' tidak valid. Pilih salah satu dari: {', '.join(CLASSES)}"
        )

    output_dir = Path("dataset") / label
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = count_existing_jpg(output_dir)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka webcam pada indeks {args.cam}.")

    is_two_hand = label in TWO_HAND_CLASSES
    is_one_hand = label in ONE_HAND_CLASSES
    auto_mode = False
    last_auto_save = 0.0
    auto_interval = 0.3  # Simpan otomatis setiap 0,3 detik

    print(f"Mengambil dataset untuk huruf '{label}' -> {output_dir}")
    print("Kontrol: [SPASI] simpan 1 foto | [a] toggle auto (0,3 dtk) | [q] keluar")

    with create_hands(static_image_mode=False, max_num_hands=2) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Gagal membaca frame dari webcam.")
                break

            # Frame tidak di-flip agar orientasi konsisten dengan training dan demo
            raw_frame = frame.copy()
            rgb_frame = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            detected_hands = results.multi_hand_landmarks or []
            num_hands = len(detected_hands)

            # Tentukan status validasi jumlah tangan dan peringatan layar
            warning_text = ""
            can_save = True
            if is_two_hand:
                if num_hands == 0:
                    warning_text = "PERINGATAN: Tidak ada tangan terdeteksi (butuh 2 tangan)"
                    can_save = False
                elif num_hands == 1:
                    warning_text = "PERINGATAN: Huruf 2 tangan, baru 1 tangan terdeteksi!"
                    can_save = False
            elif is_one_hand:
                if num_hands == 0:
                    warning_text = "PERINGATAN: Tidak ada tangan terdeteksi (butuh 1 tangan)"
                    can_save = False
                elif num_hands >= 2:
                    warning_text = "PERINGATAN: Huruf 1 tangan, terdeteksi 2 tangan!"
                    can_save = False

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("a"):
                auto_mode = not auto_mode
                last_auto_save = time.time()
            elif key == ord(" "):
                if can_save:
                    save_frame(raw_frame, output_dir, label)
                    saved_count += 1

            # Mode simpan otomatis setiap 0,3 detik jika syarat jumlah tangan terpenuhi
            now = time.time()
            if auto_mode and saved_count < args.target:
                if can_save and (now - last_auto_save) >= auto_interval:
                    save_frame(raw_frame, output_dir, label)
                    saved_count += 1
                    last_auto_save = now
            elif auto_mode and saved_count >= args.target:
                auto_mode = False

            # Gambar informasi status hanya pada frame tampilan (bukan raw_frame)
            display = raw_frame.copy()
            hand_req = "2 tangan" if is_two_hand else "1 tangan"
            auto_status = "ON" if auto_mode else "OFF"

            cv2.putText(
                display,
                f"Huruf: {label} ({hand_req}) | Tersimpan: {saved_count}/{args.target}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display,
                f"Tangan terdeteksi: {num_hands} | Mode Auto [a]: {auto_status}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
            cv2.putText(
                display,
                "[SPASI] Simpan | [a] Auto 0.3s | [q] Keluar",
                (15, display.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            if warning_text:
                # Peringatan berwarna merah (BGR: 0, 0, 255)
                cv2.putText(
                    display,
                    warning_text,
                    (15, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow(f"Capture BISINDO - {label}", display)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai. Total foto di {output_dir}: {saved_count}")


if __name__ == "__main__":
    main()
