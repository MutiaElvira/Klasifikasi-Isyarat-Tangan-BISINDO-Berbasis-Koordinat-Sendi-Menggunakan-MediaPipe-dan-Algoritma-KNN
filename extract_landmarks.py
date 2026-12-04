"""Skrip ekstraksi landmark MediaPipe dari foto dataset menjadi landmarks.csv."""

import argparse
from pathlib import Path
import cv2
import pandas as pd

from features import (
    CLASSES,
    CSV_COLUMNS,
    TWO_HAND_CLASSES,
    create_hands,
    extract_features,
)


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
        default="output/landmarks.csv",
        help="Nama berkas CSV keluaran (default: output/landmarks.csv).",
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
            expected_hands = 2 if label in TWO_HAND_CLASSES else 1
            if not class_dir.exists():
                summary.append((label, 0, 0, 0, 0))
                continue

            image_paths = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
            )
            extracted_count = 0
            skipped_none = 0
            skipped_mismatch = 0

            for img_path in image_paths:
                image = cv2.imread(str(img_path))
                if image is None:
                    skipped_none += 1
                    continue

                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_image)
                detected = results.multi_hand_landmarks

                # Lewati foto jika tangan tidak terdeteksi sama sekali
                if not detected:
                    skipped_none += 1
                    continue

                # Lewati foto jika jumlah tangan tidak sesuai aturan kelas (1 vs 2 tangan)
                if len(detected) != expected_hands:
                    skipped_mismatch += 1
                    continue

                features = extract_features(detected)
                if features is None:
                    skipped_none += 1
                    continue

                rows.append([label] + features.tolist())
                extracted_count += 1

            summary.append(
                (label, len(image_paths), extracted_count, skipped_none, skipped_mismatch)
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(output_path, index=False)

    print("\nRingkasan Ekstraksi Landmark per Kelas:")
    print(f"{'Kelas':<6} {'Total':>7} {'Berhasil':>10} {'0 Tangan':>10} {'Beda Jml':>10}")
    print("-" * 47)
    total_all = total_ok = total_none = total_mis = 0
    for label, total, ok, s_none, s_mis in summary:
        print(f"{label:<6} {total:>7} {ok:>10} {s_none:>10} {s_mis:>10}")
        total_all += total
        total_ok += ok
        total_none += s_none
        total_mis += s_mis

    print("-" * 47)
    print(f"{'TOTAL':<6} {total_all:>7} {total_ok:>10} {total_none:>10} {total_mis:>10}")
    print(f"\nData fitur disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
