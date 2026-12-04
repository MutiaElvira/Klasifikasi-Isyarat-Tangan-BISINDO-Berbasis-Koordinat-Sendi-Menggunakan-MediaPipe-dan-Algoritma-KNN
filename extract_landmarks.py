"""Skrip ekstraksi landmark MediaPipe dari foto dataset menjadi landmarks.csv."""

import argparse
from pathlib import Path
import cv2
import pandas as pd

from features import CLASSES, CSV_COLUMNS, create_hands, extract_features


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Ekstrak fitur landmark tangan dari folder dataset ke CSV."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        help="Folder induk dataset berisi subfolder kelas (default: dataset).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="landmarks.csv",
        help="Nama berkas CSV keluaran (default: landmarks.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    rows = []
    summary = []

    # Gunakan static_image_mode=True untuk pemrosesan foto statis
    with create_hands(static_image_mode=True, max_num_hands=2) as hands:
        for label in CLASSES:
            class_dir = dataset_dir / label
            if not class_dir.exists():
                summary.append((label, 0, 0, 0))
                continue

            image_paths = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
            )
            extracted_count = 0
            skipped_count = 0

            for img_path in image_paths:
                image = cv2.imread(str(img_path))
                if image is None:
                    skipped_count += 1
                    continue

                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_image)
                features = extract_features(results.multi_hand_landmarks)

                # Lewati foto jika tangan tidak terdeteksi
                if features is None:
                    skipped_count += 1
                    continue

                rows.append([label] + features.tolist())
                extracted_count += 1

            summary.append((label, len(image_paths), extracted_count, skipped_count))

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(args.output, index=False)

    print("\nRingkasan Ekstraksi Landmark per Kelas:")
    print(f"{'Kelas':<6} {'Total':>7} {'Berhasil':>10} {'Dilewati':>10}")
    print("-" * 37)
    total_all = total_ok = total_skip = 0
    for label, total, ok, skip in summary:
        print(f"{label:<6} {total:>7} {ok:>10} {skip:>10}")
        total_all += total
        total_ok += ok
        total_skip += skip

    print("-" * 37)
    print(f"{'TOTAL':<6} {total_all:>7} {total_ok:>10} {total_skip:>10}")
    print(f"\nData fitur disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
