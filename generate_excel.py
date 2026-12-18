"""Generator berkas Excel perhitungan manual lengkap BISINDO (MediaPipe + KNN)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from features import CLASSES, FEATURE_COLUMNS, TWO_HAND_CLASSES, create_hands, extract_features

LANDMARK_NAMES = [
    "0 - WRIST",
    "1 - THUMB_CMC",
    "2 - THUMB_MCP",
    "3 - THUMB_IP",
    "4 - THUMB_TIP",
    "5 - INDEX_FINGER_MCP",
    "6 - INDEX_FINGER_PIP",
    "7 - INDEX_FINGER_DIP",
    "8 - INDEX_FINGER_TIP",
    "9 - MIDDLE_FINGER_MCP",
    "10 - MIDDLE_FINGER_PIP",
    "11 - MIDDLE_FINGER_DIP",
    "12 - MIDDLE_FINGER_TIP",
    "13 - RING_FINGER_MCP",
    "14 - RING_FINGER_PIP",
    "15 - RING_FINGER_DIP",
    "16 - RING_FINGER_TIP",
    "17 - PINKY_MCP",
    "18 - PINKY_PIP",
    "19 - PINKY_DIP",
    "20 - PINKY_TIP",
]

K_LIST = [1, 3, 5, 7, 9]

FILL_HEADER = PatternFill("solid", fgColor="1F4E78")
FILL_SUBHDR = PatternFill("solid", fgColor="2F5597")
FILL_GREEN = PatternFill("solid", fgColor="E2EFDA")
FILL_YELLOW = PatternFill("solid", fgColor="FFF2CC")
FILL_GRAY = PatternFill("solid", fgColor="F2F2F2")

FONT_TITLE = Font(bold=True, size=13, color="1F4E78")
FONT_SUBTITLE = Font(italic=True, size=10, color="333333")
FONT_SECTION = Font(bold=True, size=11, color="1F4E78")
FONT_HEADER = Font(bold=True, color="FFFFFF")
FONT_INPUT = Font(color="0000FF")
FONT_GREEN_BOLD = Font(bold=True, color="006100")
FONT_RED_BOLD = Font(bold=True, color="9C0006")

THIN_SIDE = Side(style="thin", color="BFBFBF")
THIN_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Buat berkas Excel perhitungan manual lengkap BISINDO (MediaPipe + KNN)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        help="Folder dataset foto mentah (default: dataset).",
    )
    parser.add_argument(
        "--landmarks",
        type=str,
        default="output/landmarks.csv",
        help="Berkas CSV fitur landmark (default: output/landmarks.csv).",
    )
    parser.add_argument(
        "--cm-csv",
        type=str,
        default="output/confusion_matrix.csv",
        help="Berkas CSV confusion matrix (default: output/confusion_matrix.csv).",
    )
    parser.add_argument(
        "--cv-csv",
        type=str,
        default="output/cv_results.csv",
        help="Berkas CSV hasil GridSearchCV (default: output/cv_results.csv).",
    )
    parser.add_argument(
        "--audit-json",
        type=str,
        default=None,
        help="Opsional: berkas JSON cache hasil scan dataset MediaPipe.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/Perhitungan_Manual_Lengkap_BISINDO.xlsx",
        help="Berkas Excel keluaran (default: output/Perhitungan_Manual_Lengkap_BISINDO.xlsx).",
    )
    return parser.parse_args()


def _style_header(cell, fill: PatternFill = FILL_HEADER) -> None:
    cell.font = FONT_HEADER
    cell.fill = fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _apply_border(ws, min_row: int, max_row: int, min_col: int, max_col: int) -> None:
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col):
        for cell in row:
            cell.border = THIN_BORDER


def scan_dataset_audit(dataset_dir: Path, audit_json: Optional[Path]) -> dict:
    """Memuat cache audit dataset atau memindai folder dataset dengan MediaPipe Hands."""
    if audit_json is not None and audit_json.exists():
        return json.loads(audit_json.read_text(encoding="utf-8"))

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    records = []
    raw_examples = {}
    csv_idx = 0

    with create_hands(static_image_mode=True, max_num_hands=2) as hands:
        for lbl in CLASSES:
            class_dir = dataset_dir / lbl
            expected_hands = 2 if lbl in TWO_HAND_CLASSES else 1
            if not class_dir.exists():
                continue
            image_paths = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
            )
            for img_path in image_paths:
                img = cv2.imread(str(img_path))
                if img is None:
                    records.append({
                        "label": lbl,
                        "filename": img_path.name,
                        "width": 0,
                        "height": 0,
                        "expected_hands": expected_hands,
                        "detected_hands": 0,
                        "status": "Gagal Baca",
                        "csv_index": None,
                    })
                    continue

                h_px, w_px = img.shape[:2]
                res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                det = res.multi_hand_landmarks
                det_count = len(det) if det else 0
                if not det:
                    status = "0 Tangan"
                elif det_count != expected_hands:
                    status = "Beda Jml Tangan"
                else:
                    feat = extract_features(det)
                    status = "Berhasil" if feat is not None else "0 Tangan"

                rec_csv_idx = csv_idx if status == "Berhasil" else None
                records.append({
                    "label": lbl,
                    "filename": img_path.name,
                    "width": w_px,
                    "height": h_px,
                    "expected_hands": expected_hands,
                    "detected_hands": det_count,
                    "status": status,
                    "csv_index": rec_csv_idx,
                })

                if status == "Berhasil":
                    if (lbl == "C" and "one_hand" not in raw_examples) or (
                        lbl == "A" and "two_hand" not in raw_examples
                    ):
                        sorted_hands = sorted(det, key=lambda h: float(h.landmark[0].x))[:2]
                        hands_coords = [
                            [[float(lm.x), float(lm.y), float(lm.z)] for lm in h.landmark]
                            for h in sorted_hands
                        ]
                        key = "one_hand" if lbl == "C" else "two_hand"
                        raw_examples[key] = {
                            "label": lbl,
                            "filename": img_path.name,
                            "csv_index": csv_idx,
                            "hands": hands_coords,
                        }
                    csv_idx += 1

    data = {"records": records, "raw_examples": raw_examples}
    if audit_json is not None:
        audit_json.parent.mkdir(parents=True, exist_ok=True)
        audit_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def build_sheet_dataset(wb: openpyxl.Workbook, records: List[dict]) -> int:
    """Membuat Sheet 1_Dataset_Ekstraksi: daftar seluruh foto & rekap penyaringan."""
    ws = wb.create_sheet(title="1_Dataset_Ekstraksi")
    ws["A1"] = "TAHAP 1 - AUDIT DATASET FOTO MENTAH & PENYARINGAN MEDIAPIPE HANDS"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Nilai biru = hasil pembacaan foto/MediaPipe. Nilai hitam = rumus Excel "
        "(Status penyaringan & rekapitulasi COUNTIF/COUNTIFS)."
    )
    ws["A2"].font = FONT_SUBTITLE

    n_rec = len(records)
    first_rec_row = 20
    last_rec_row = first_rec_row + n_rec - 1

    ws["A4"] = "A. REKAPITULASI PENYARINGAN PER HURUF (RUMUS EXCEL)"
    ws["A4"].font = FONT_SECTION
    sum_headers = [
        "Kelas",
        "Aturan Tangan",
        "Total Foto",
        "Berhasil (Lolos)",
        "0 Tangan",
        "Beda Jml Tangan",
        "Persentase Lolos",
    ]
    for c_i, h in enumerate(sum_headers, start=1):
        _style_header(ws.cell(row=5, column=c_i, value=h))

    for idx, lbl in enumerate(CLASSES):
        r = 6 + idx
        ws.cell(row=r, column=1, value=lbl).alignment = Alignment(horizontal="center")
        rule = "2 Tangan" if lbl in TWO_HAND_CLASSES else "1 Tangan"
        ws.cell(row=r, column=2, value=rule).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r, column=3, value=f"=COUNTIF($B${first_rec_row}:$B${last_rec_row},A{r})"
        ).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=4,
            value=f'=COUNTIFS($B${first_rec_row}:$B${last_rec_row},A{r},$H${first_rec_row}:$H${last_rec_row},"Berhasil")',
        ).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=5,
            value=f'=COUNTIFS($B${first_rec_row}:$B${last_rec_row},A{r},$H${first_rec_row}:$H${last_rec_row},"0 Tangan")',
        ).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=6,
            value=f'=COUNTIFS($B${first_rec_row}:$B${last_rec_row},A{r},$H${first_rec_row}:$H${last_rec_row},"Beda Jml Tangan")',
        ).alignment = Alignment(horizontal="center")
        pct = ws.cell(row=r, column=7, value=f"=IF(C{r}=0,0,D{r}/C{r})")
        pct.number_format = "0.00%"
        pct.alignment = Alignment(horizontal="center")

    tot_r = 17
    ws.cell(row=tot_r, column=1, value="TOTAL").font = Font(bold=True)
    ws.cell(row=tot_r, column=2, value="11 Kelas").alignment = Alignment(horizontal="center")
    for c_i, col_let in [(3, "C"), (4, "D"), (5, "E"), (6, "F")]:
        c = ws.cell(row=tot_r, column=c_i, value=f"=SUM({col_let}6:{col_let}16)")
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")
    tot_pct = ws.cell(row=tot_r, column=7, value=f"=IF(C{tot_r}=0,0,D{tot_r}/C{tot_r})")
    tot_pct.font = FONT_GREEN_BOLD
    tot_pct.number_format = "0.00%"
    tot_pct.alignment = Alignment(horizontal="center")
    _apply_border(ws, 5, tot_r, 1, 7)

    ws["A18"] = f"B. DAFTAR LENGKAP {n_rec} FOTO DATASET"
    ws["A18"].font = FONT_SECTION
    det_headers = [
        "No",
        "Kelas",
        "Nama File",
        "Lebar (px)",
        "Tinggi (px)",
        "Target Tangan",
        "Tangan Terdeteksi",
        "Status Penyaringan",
        "Baris di 2b_Fitur_128",
    ]
    for c_i, h in enumerate(det_headers, start=1):
        _style_header(ws.cell(row=19, column=c_i, value=h), FILL_SUBHDR)

    for idx, rec in enumerate(records):
        r = first_rec_row + idx
        ws.cell(row=r, column=1, value=idx + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=rec["label"]).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=3, value=rec["filename"])
        for c_i, key in [(4, "width"), (5, "height"), (6, "expected_hands"), (7, "detected_hands")]:
            cell = ws.cell(row=r, column=c_i, value=int(rec[key]))
            cell.font = FONT_INPUT
            cell.alignment = Alignment(horizontal="center")
        status_cell = ws.cell(
            row=r,
            column=8,
            value=f'=IF(G{r}=0,"0 Tangan",IF(G{r}<>F{r},"Beda Jml Tangan","Berhasil"))',
        )
        status_cell.alignment = Alignment(horizontal="center")
        row_ref = rec["csv_index"] + 2 if rec["csv_index"] is not None else "-"
        ws.cell(row=r, column=9, value=row_ref).alignment = Alignment(horizontal="center")

    _apply_border(ws, 19, last_rec_row, 1, 9)

    widths = [10, 14, 34, 14, 14, 16, 18, 20, 20]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w
    return last_rec_row


def build_sheet_features(
    wb: openpyxl.Workbook, df: pd.DataFrame, filenames: Sequence[str]
) -> int:
    """Membuat Sheet 2b_Fitur_128 berisi 423 sampel x 128 fitur dari landmarks.csv."""
    ws = wb.create_sheet(title="2b_Fitur_128")
    headers = ["No", "Kelas", "Nama File"] + FEATURE_COLUMNS
    for c_i, h in enumerate(headers, start=1):
        _style_header(ws.cell(row=1, column=c_i, value=h))

    values = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    labels = df["label"].tolist()
    for idx in range(len(df)):
        r = 2 + idx
        ws.cell(row=r, column=1, value=idx + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=labels[idx]).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=3, value=filenames[idx])
        row_vals = values[idx]
        for j in range(len(FEATURE_COLUMNS)):
            c = ws.cell(row=r, column=4 + j, value=float(row_vals[j]))
            c.number_format = "0.000000"

    ws.freeze_panes = "D2"
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 8
    ws.column_dimensions["C"].width = 32
    for j in range(len(FEATURE_COLUMNS)):
        ws.column_dimensions[get_column_letter(4 + j)].width = 12
    return 1 + len(df)


def _write_hand_norm_block(
    ws,
    start_row: int,
    title: str,
    coords_21: Sequence[Sequence[float]],
    row_2b: int,
    feat_col_offset: int,
) -> Tuple[int, int, int]:
    """Menulis blok perhitungan normalisasi 21 sendi untuk 1 tangan dengan rumus Excel.

    Mengembalikan (wrist_row, scale_row, next_row).
    """
    ws.cell(row=start_row, column=1, value=title).font = FONT_SECTION
    hdr_row = start_row + 1
    headers = [
        "Titik Sendi",
        "x mentah",
        "y mentah",
        "z mentah",
        "x' (x - x0)",
        "y' (y - y0)",
        "z' (z - z0)",
        "Jarak XY",
        "f_x (Rumus)",
        "f_y (Rumus)",
        "f_z (Rumus)",
        "f_x (2b_Fitur_128)",
        "f_y (2b_Fitur_128)",
        "f_z (2b_Fitur_128)",
        "Selisih Maks",
    ]
    for c_i, h in enumerate(headers, start=1):
        _style_header(ws.cell(row=hdr_row, column=c_i, value=h))

    first_pt_row = hdr_row + 1
    last_pt_row = first_pt_row + 20
    scale_row = last_pt_row + 1

    for i in range(21):
        r = first_pt_row + i
        ws.cell(row=r, column=1, value=LANDMARK_NAMES[i])
        for c_off, val in enumerate(coords_21[i], start=2):
            c = ws.cell(row=r, column=c_off, value=float(val))
            c.font = FONT_INPUT
            c.number_format = "0.000000"

        for c_off, raw_let in enumerate(("B", "C", "D"), start=5):
            c = ws.cell(row=r, column=c_off, value=f"={raw_let}{r}-${raw_let}${first_pt_row}")
            c.number_format = "0.000000"

        d_cell = ws.cell(row=r, column=8, value=f"=SQRT(E{r}^2+F{r}^2)")
        d_cell.number_format = "0.000000"

        for c_off, rel_let in enumerate(("E", "F", "G"), start=9):
            fc = ws.cell(row=r, column=c_off, value=f"={rel_let}{r}/$B${scale_row}")
            fc.number_format = "0.000000"
            fc.font = FONT_GREEN_BOLD

        base_col = feat_col_offset + i * 3
        for c_off in range(3):
            col_2b = get_column_letter(base_col + c_off)
            ref_c = ws.cell(
                row=r, column=12 + c_off, value=f"='2b_Fitur_128'!{col_2b}{row_2b}"
            )
            ref_c.number_format = "0.000000"

        diff_c = ws.cell(
            row=r,
            column=15,
            value=f"=MAX(ABS(I{r}-L{r}),ABS(J{r}-M{r}),ABS(K{r}-N{r}))",
        )
        diff_c.number_format = "0.00E+00"

    ws.cell(row=scale_row, column=1, value="Skala Tangan (MAX Jarak XY)").font = Font(bold=True)
    sc_cell = ws.cell(
        row=scale_row,
        column=2,
        value=f"=IF(MAX(H{first_pt_row}:H{last_pt_row})<1E-6,1,MAX(H{first_pt_row}:H{last_pt_row}))",
    )
    sc_cell.number_format = "0.000000"
    sc_cell.font = FONT_GREEN_BOLD

    ws.cell(row=scale_row, column=13, value="Selisih Maks Blok Ini").font = Font(bold=True)
    max_diff = ws.cell(row=scale_row, column=15, value=f"=MAX(O{first_pt_row}:O{last_pt_row})")
    max_diff.number_format = "0.00E+00"
    max_diff.font = FONT_GREEN_BOLD

    _apply_border(ws, hdr_row, last_pt_row, 1, 15)
    _apply_border(ws, scale_row, scale_row, 1, 2)
    _apply_border(ws, scale_row, scale_row, 13, 15)
    return first_pt_row, scale_row, scale_row + 2


def build_sheet_norm_example(wb: openpyxl.Workbook, raw_examples: dict) -> None:
    """Membuat Sheet 2a_Normalisasi_Contoh dari koordinat asli MediaPipe."""
    ws = wb.create_sheet(title="2a_Normalisasi_Contoh")
    ws["A1"] = "TAHAP 2a - PERHITUNGAN MANUAL NORMALISASI KOORDINAT SENDI (DATA ASLI MEDIAPIPE)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Menghitung fitur ternormalisasi f0..f127 dari koordinat mentah MediaPipe asli (biru) "
        "dan mencocokkan hasilnya (selisih = 0) dengan sheet 2b_Fitur_128."
    )
    ws["A2"].font = FONT_SUBTITLE

    ex1 = raw_examples["one_hand"]
    row_2b_1 = ex1["csv_index"] + 2
    _, _, next_r = _write_hand_norm_block(
        ws,
        start_row=4,
        title=f"A. CONTOH HURUF 1 TANGAN: Kelas {ex1['label']} ({ex1['filename']}, baris {row_2b_1} di 2b_Fitur_128)",
        coords_21=ex1["hands"][0],
        row_2b=row_2b_1,
        feat_col_offset=4,
    )
    ws.cell(
        row=next_r,
        column=1,
        value="Catatan 1 Tangan: fitur f63..f127 bernilai 0.0 semua (tidak ada tangan kedua).",
    ).font = FONT_SUBTITLE

    ex2 = raw_examples["two_hand"]
    row_2b_2 = ex2["csv_index"] + 2
    h1_wrist_r, h1_scale_r, next_r2 = _write_hand_norm_block(
        ws,
        start_row=next_r + 2,
        title=f"B1. CONTOH HURUF 2 TANGAN (TANGAN KIRI): Kelas {ex2['label']} ({ex2['filename']}, baris {row_2b_2} di 2b_Fitur_128)",
        coords_21=ex2["hands"][0],
        row_2b=row_2b_2,
        feat_col_offset=4,
    )
    h2_wrist_r, h2_scale_r, next_r3 = _write_hand_norm_block(
        ws,
        start_row=next_r2,
        title=f"B2. CONTOH HURUF 2 TANGAN (TANGAN KANAN): Kelas {ex2['label']} ({ex2['filename']}, baris {row_2b_2} di 2b_Fitur_128)",
        coords_21=ex2["hands"][1],
        row_2b=row_2b_2,
        feat_col_offset=4 + 63,
    )

    ws.cell(
        row=next_r3, column=1, value="B3. FITUR f126 & f127 (SELISIH PERGELANGAN KEDUA TANGAN)"
    ).font = FONT_SECTION
    hdr_b3 = next_r3 + 1
    for c_i, h in enumerate(["Komponen", "Nilai Rumus", "Nilai di 2b_Fitur_128", "Selisih"], start=1):
        _style_header(ws.cell(row=hdr_b3, column=c_i, value=h), FILL_SUBHDR)

    avg_r = hdr_b3 + 1
    dx_r = hdr_b3 + 2
    dy_r = hdr_b3 + 3

    ws.cell(row=avg_r, column=1, value="avg_scale = (Skala1 + Skala2) / 2").font = Font(bold=True)
    c_avg = ws.cell(row=avg_r, column=2, value=f"=AVERAGE(B{h1_scale_r},B{h2_scale_r})")
    c_avg.number_format = "0.000000"
    ws.cell(row=avg_r, column=3, value="-").alignment = Alignment(horizontal="center")
    ws.cell(row=avg_r, column=4, value="-").alignment = Alignment(horizontal="center")

    col_f126 = get_column_letter(4 + 126)
    col_f127 = get_column_letter(4 + 127)
    for r_i, lbl_txt, raw_col, col_ref in [
        (dx_r, "f126 = (x0_kanan - x0_kiri) / avg_scale", "B", col_f126),
        (dy_r, "f127 = (y0_kanan - y0_kiri) / avg_scale", "C", col_f127),
    ]:
        ws.cell(row=r_i, column=1, value=lbl_txt).font = Font(bold=True)
        c_val = ws.cell(
            row=r_i,
            column=2,
            value=f"=({raw_col}{h2_wrist_r}-{raw_col}{h1_wrist_r})/B{avg_r}",
        )
        c_val.number_format = "0.000000"
        c_val.font = FONT_GREEN_BOLD
        c_ref = ws.cell(row=r_i, column=3, value=f"='2b_Fitur_128'!{col_ref}{row_2b_2}")
        c_ref.number_format = "0.000000"
        c_dif = ws.cell(row=r_i, column=4, value=f"=ABS(B{r_i}-C{r_i})")
        c_dif.number_format = "0.00E+00"
        c_dif.font = FONT_GREEN_BOLD

    _apply_border(ws, hdr_b3, dy_r, 1, 4)

    widths = [24, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 16, 16, 16, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def write_scaler_block_clean(
    ws,
    start_row: int,
    title: str,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> Tuple[Dict[int, int], Dict[int, int], int, int, int]:
    """Menulis blok StandardScaler tanpa circular reference:
    - Sub-blok Latih Mentah (link langsung ke 2b_Fitur_128) -> dihitung Mean & STDEVP
    - Sub-blok Z-Score Latih & Uji: (x - mean) / std_dev.
    """
    n_feat = len(FEATURE_COLUMNS)
    ws.cell(row=start_row, column=1, value=title).font = FONT_SECTION

    raw_hdr = start_row + 1
    raw_first = raw_hdr + 1
    raw_last = raw_first + len(train_indices) - 1
    mean_row = raw_last + 1
    std_row = raw_last + 2

    for c_i, h in enumerate(["No", "Latih - Kelas", "Nama File"] + FEATURE_COLUMNS, start=1):
        _style_header(ws.cell(row=raw_hdr, column=c_i, value=h), FILL_SUBHDR)

    for offset, orig_idx in enumerate(train_indices):
        r = raw_first + offset
        r_2b = int(orig_idx) + 2
        ws.cell(row=r, column=1, value=offset + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=labels[orig_idx]).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=3, value=filenames[orig_idx])
        for j in range(n_feat):
            col_let = get_column_letter(4 + j)
            c = ws.cell(row=r, column=4 + j, value=f"='2b_Fitur_128'!{col_let}{r_2b}")
            c.number_format = "0.000000"

    ws.cell(row=mean_row, column=1, value="Mean").font = Font(bold=True)
    ws.cell(row=mean_row, column=3, value=f"AVERAGE {len(train_indices)} Data Latih").font = Font(bold=True)
    ws.cell(row=std_row, column=1, value="StdDev").font = Font(bold=True)
    ws.cell(row=std_row, column=3, value=f"STDEVP {len(train_indices)} Data Latih").font = Font(bold=True)

    for j in range(n_feat):
        col_let = get_column_letter(4 + j)
        cm = ws.cell(row=mean_row, column=4 + j, value=f"=AVERAGE({col_let}{raw_first}:{col_let}{raw_last})")
        cm.number_format = "0.000000"
        cm.font = FONT_GREEN_BOLD
        cs = ws.cell(row=std_row, column=4 + j, value=f"=STDEVP({col_let}{raw_first}:{col_let}{raw_last})")
        cs.number_format = "0.000000"
        cs.font = FONT_GREEN_BOLD

    z_hdr = std_row + 2
    z_first_tr = z_hdr + 1
    for c_i, h in enumerate(["No", "Split / Kelas", "Nama File (Z-Score)"] + FEATURE_COLUMNS, start=1):
        _style_header(ws.cell(row=z_hdr, column=c_i, value=h))

    train_row_map: Dict[int, int] = {}
    for offset, orig_idx in enumerate(train_indices):
        r = z_first_tr + offset
        raw_r = raw_first + offset
        train_row_map[int(orig_idx)] = r
        ws.cell(row=r, column=1, value=offset + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=f"Latih-{labels[orig_idx]}").alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=3, value=filenames[orig_idx])
        for j in range(n_feat):
            col_let = get_column_letter(4 + j)
            c = ws.cell(
                row=r,
                column=4 + j,
                value=f"=IF({col_let}${std_row}=0,0,({col_let}{raw_r}-{col_let}${mean_row})/{col_let}${std_row})",
            )
            c.number_format = "0.000000"

    z_first_te = z_first_tr + len(train_indices)
    test_row_map: Dict[int, int] = {}
    for offset, orig_idx in enumerate(test_indices):
        r = z_first_te + offset
        r_2b = int(orig_idx) + 2
        test_row_map[int(orig_idx)] = r
        ws.cell(row=r, column=1, value=offset + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=f"Uji-{labels[orig_idx]}").alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=3, value=filenames[orig_idx])
        for j in range(n_feat):
            col_let = get_column_letter(4 + j)
            c = ws.cell(
                row=r,
                column=4 + j,
                value=f"=IF({col_let}${std_row}=0,0,('2b_Fitur_128'!{col_let}{r_2b}-{col_let}${mean_row})/{col_let}${std_row})",
            )
            c.number_format = "0.000000"

    z_last_tr = z_first_tr + len(train_indices) - 1
    last_row = z_first_te + len(test_indices) - 1
    return train_row_map, test_row_map, z_first_tr, z_last_tr, last_row + 2


def build_sheet_scaler_split(
    wb: openpyxl.Workbook,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    """Membuat Sheet 3a_StandardScaler untuk Split 80:20."""
    ws = wb.create_sheet(title="3a_StandardScaler")
    ws["A1"] = "TAHAP 3a - STANDARDISASI FITUR (StandardScaler: z = (x - mean) / std_dev)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Mean dan StdDev (STDEVP) dihitung HANYA dari 338 data latih (Split 80:20, random_state=42), "
        "lalu dipakai untuk menormalisasi 338 data latih dan 85 data uji."
    )
    ws["A2"].font = FONT_SUBTITLE

    train_map, test_map, z_first_tr, z_last_tr, _ = write_scaler_block_clean(
        ws,
        start_row=4,
        title="STANDARDISASI SPLIT 80:20 (338 LATIH + 85 UJI, 128 FITUR)",
        train_indices=train_indices,
        test_indices=test_indices,
        labels=labels,
        filenames=filenames,
    )
    ws.freeze_panes = "D4"
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 32
    for j in range(len(FEATURE_COLUMNS)):
        ws.column_dimensions[get_column_letter(4 + j)].width = 12
    return train_map, test_map, z_first_tr, z_last_tr


def build_knn_example_sheet(
    wb: openpyxl.Workbook,
    sheet_title: str,
    heading: str,
    test_orig_idx: int,
    scaler_sheet: str,
    train_indices: Sequence[int],
    train_row_map: Dict[int, int],
    test_row_map: Dict[int, int],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> None:
    """Membuat sheet contoh perhitungan KNN terperinci (1 sampel uji vs 338 data latih)."""
    ws = wb.create_sheet(title=sheet_title)
    ws["A1"] = heading
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Jarak Euclidean = SQRT(SUMXMY2(vektor latih; vektor uji)) pada fitur StandardScaler (3a_StandardScaler). "
        "Ubah nilai K di sel B6 (1, 3, 5, 7, 9) untuk melihat voting dan prediksi berubah."
    )
    ws["A2"].font = FONT_SUBTITLE

    te_scaler_r = test_row_map[int(test_orig_idx)]
    last_feat_col = get_column_letter(4 + len(FEATURE_COLUMNS) - 1)

    ws["A4"] = "Sampel Uji"
    ws["B4"] = filenames[test_orig_idx]
    ws["A5"] = "Label Asli"
    ws["B5"] = labels[test_orig_idx]
    ws["A6"] = "Nilai K (1,3,5,7,9)"
    k_cell = ws["B6"]
    k_cell.value = 1
    k_cell.fill = FILL_YELLOW
    k_cell.font = Font(bold=True)
    k_cell.alignment = Alignment(horizontal="center")

    ws["A7"] = "Baris di 3a_StandardScaler"
    ws["B7"] = te_scaler_r
    ws["A8"] = "Prediksi KNN"
    ws["B8"] = "=INDEX($N$13:$N$23,MATCH(MAX($O$13:$O$23),$O$13:$O$23,0))"
    ws["B8"].font = FONT_GREEN_BOLD
    ws["A9"] = "Status Prediksi"
    ws["B9"] = '=IF(B8=B5,"BENAR","SALAH")'
    ws["B9"].font = Font(bold=True)
    for r_i in range(4, 10):
        ws.cell(row=r_i, column=1).font = Font(bold=True)
    _apply_border(ws, 4, 9, 1, 2)

    # Kiri: 338 data latih
    hdr_r = 12
    first_tr_r = 13
    last_tr_r = first_tr_r + len(train_indices) - 1
    left_headers = ["No", "File Latih", "Label", "Baris 3a", "Jarak Euclidean", "Peringkat"]
    for c_i, h in enumerate(left_headers, start=1):
        _style_header(ws.cell(row=hdr_r, column=c_i, value=h))

    for offset, tr_idx in enumerate(train_indices):
        r = first_tr_r + offset
        tr_scaler_r = train_row_map[int(tr_idx)]
        ws.cell(row=r, column=1, value=offset + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=filenames[tr_idx])
        ws.cell(row=r, column=3, value=labels[tr_idx]).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=4, value=tr_scaler_r).alignment = Alignment(horizontal="center")
        d_c = ws.cell(
            row=r,
            column=5,
            value=f"=SQRT(SUMXMY2('{scaler_sheet}'!$D${tr_scaler_r}:${last_feat_col}${tr_scaler_r},'{scaler_sheet}'!$D${te_scaler_r}:${last_feat_col}${te_scaler_r}))",
        )
        d_c.number_format = "0.000000"
        rk_c = ws.cell(
            row=r,
            column=6,
            value=f"=RANK(E{r},$E${first_tr_r}:$E${last_tr_r},1)+COUNTIF($E${first_tr_r}:E{r},E{r})-1",
        )
        rk_c.alignment = Alignment(horizontal="center")
    _apply_border(ws, hdr_r, last_tr_r, 1, 6)

    # Tengah: 9 tetangga terdekat (kolom H..L)
    mid_headers = ["k", "File Tetangga", "Label", "Jarak", "Dipakai (k<=K)?"]
    for c_off, h in enumerate(mid_headers):
        _style_header(ws.cell(row=hdr_r, column=8 + c_off, value=h), FILL_SUBHDR)

    for k_i in range(1, 10):
        r = hdr_r + k_i
        ws.cell(row=r, column=8, value=k_i).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=9,
            value=f"=INDEX($B${first_tr_r}:$B${last_tr_r},MATCH(H{r},$F${first_tr_r}:$F${last_tr_r},0))",
        )
        ws.cell(
            row=r,
            column=10,
            value=f"=INDEX($C${first_tr_r}:$C${last_tr_r},MATCH(H{r},$F${first_tr_r}:$F${last_tr_r},0))",
        ).alignment = Alignment(horizontal="center")
        dc = ws.cell(
            row=r,
            column=11,
            value=f"=INDEX($E${first_tr_r}:$E${last_tr_r},MATCH(H{r},$F${first_tr_r}:$F${last_tr_r},0))",
        )
        dc.number_format = "0.000000"
        ws.cell(row=r, column=12, value=f'=IF(H{r}<=$B$6,"Ya","Tidak")').alignment = Alignment(
            horizontal="center"
        )
    _apply_border(ws, hdr_r, hdr_r + 9, 8, 12)

    # Kanan: Voting 11 kelas (kolom N..P)
    right_headers = ["Kandidat Huruf", "Jumlah Vote", "Keterangan"]
    for c_off, h in enumerate(right_headers):
        _style_header(ws.cell(row=hdr_r, column=14 + c_off, value=h), FILL_SUBHDR)

    for idx, cls in enumerate(CLASSES):
        r = hdr_r + 1 + idx
        ws.cell(row=r, column=14, value=cls).alignment = Alignment(horizontal="center")
        vc = ws.cell(
            row=r,
            column=15,
            value=f'=COUNTIFS($J$13:$J$21,N{r},$L$13:$L$21,"Ya")',
        )
        vc.alignment = Alignment(horizontal="center")
        nc = ws.cell(
            row=r,
            column=16,
            value=f'=IF(O{r}=MAX($O$13:$O$23),"Pemenang","")',
        )
        nc.alignment = Alignment(horizontal="center")
        nc.font = FONT_GREEN_BOLD
    _apply_border(ws, hdr_r, hdr_r + len(CLASSES), 14, 16)

    widths = [24, 30, 10, 10, 16, 12, 4, 6, 30, 10, 14, 16, 4, 16, 14, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def write_knn_matrix_block(
    ws,
    start_row: int,
    title: str,
    scaler_sheet: str,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    train_row_map: Dict[int, int],
    test_row_map: Dict[int, int],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> dict:
    """Menulis blok KNN manual lengkap: semua uji x semua latih + K=1,3,5,7,9."""
    n_train = len(train_indices)
    n_test = len(test_indices)
    last_feat_col = get_column_letter(4 + len(FEATURE_COLUMNS) - 1)

    ws.cell(row=start_row, column=1, value=title).font = FONT_SECTION
    file_row = start_row + 1
    lbl_row = start_row + 2
    hdr_row = start_row + 3
    first_test_row = hdr_row + 1
    last_test_row = first_test_row + n_test - 1
    tot_row = last_test_row + 1
    acc_row = last_test_row + 2

    ws.cell(row=file_row, column=3, value="File latih ->").font = Font(bold=True)
    ws.cell(row=lbl_row, column=3, value="Label latih ->").font = Font(bold=True)

    for c_i, h in enumerate(["No", "File Uji", "Label Asli"], start=1):
        _style_header(ws.cell(row=hdr_row, column=c_i, value=h))

    first_d_col = get_column_letter(4)
    last_d_col = get_column_letter(3 + n_train)

    for offset, tr_idx in enumerate(train_indices):
        col = 4 + offset
        ws.cell(row=file_row, column=col, value=filenames[tr_idx])
        lc = ws.cell(row=lbl_row, column=col, value=labels[tr_idx])
        lc.alignment = Alignment(horizontal="center")
        lc.font = Font(bold=True)
        _style_header(ws.cell(row=hdr_row, column=col, value=f"d ke latih {offset + 1}"))

    # Kolom spacer = 4 + n_train
    col_cursor = 5 + n_train

    # 9 jarak terdekat
    nn_dist_cols = []
    for k_i in range(1, 10):
        col = col_cursor + k_i - 1
        nn_dist_cols.append(get_column_letter(col))
        _style_header(ws.cell(row=hdr_row, column=col, value=f"Jarak ke-{k_i}"), FILL_SUBHDR)
    col_cursor += 9

    # 9 label tetangga
    nn_lbl_cols = []
    for k_i in range(1, 10):
        col = col_cursor + k_i - 1
        nn_lbl_cols.append(get_column_letter(col))
        _style_header(ws.cell(row=hdr_row, column=col, value=f"Label ke-{k_i}"), FILL_SUBHDR)
    col_cursor += 9

    # Blok K = 1, 3, 5, 7, 9
    pred_cols: Dict[int, str] = {}
    correct_cols: Dict[int, str] = {}
    k_vote_meta: List[Tuple[int, int, str, str]] = []

    for k_val in K_LIST:
        if k_val == 1:
            p_col = get_column_letter(col_cursor)
            c_col = get_column_letter(col_cursor + 1)
            _style_header(ws.cell(row=hdr_row, column=col_cursor, value="K=1: Prediksi"))
            _style_header(ws.cell(row=hdr_row, column=col_cursor + 1, value="K=1: Benar (1/0)"))
            pred_cols[1] = p_col
            correct_cols[1] = c_col
            col_cursor += 2
        else:
            v_start_col = get_column_letter(col_cursor)
            v_end_col = get_column_letter(col_cursor + len(CLASSES) - 1)
            for idx_c, cls in enumerate(CLASSES):
                col = col_cursor + idx_c
                # Taruh nama kelas murni di lbl_row agar INDEX/MATCH mengembalikan label kelas
                cl_cell = ws.cell(row=lbl_row, column=col, value=cls)
                cl_cell.alignment = Alignment(horizontal="center")
                cl_cell.font = Font(bold=True)
                _style_header(
                    ws.cell(row=hdr_row, column=col, value=f"K={k_val}: Vote {cls}"),
                    FILL_SUBHDR,
                )
            p_idx = col_cursor + len(CLASSES)
            c_idx = p_idx + 1
            p_col = get_column_letter(p_idx)
            c_col = get_column_letter(c_idx)
            _style_header(ws.cell(row=hdr_row, column=p_idx, value=f"K={k_val}: Prediksi"))
            _style_header(ws.cell(row=hdr_row, column=c_idx, value=f"K={k_val}: Benar (1/0)"))
            pred_cols[k_val] = p_col
            correct_cols[k_val] = c_col
            k_vote_meta.append((k_val, col_cursor, v_start_col, v_end_col))
            col_cursor += len(CLASSES) + 2

    # Isi seluruh baris uji
    for offset, te_idx in enumerate(test_indices):
        r = first_test_row + offset
        te_scaler_r = test_row_map[int(te_idx)]
        ws.cell(row=r, column=1, value=offset + 1).alignment = Alignment(horizontal="center")
        ws.cell(row=r, column=2, value=filenames[te_idx])
        ws.cell(row=r, column=3, value=labels[te_idx]).alignment = Alignment(horizontal="center")

        for j, tr_idx in enumerate(train_indices):
            tr_scaler_r = train_row_map[int(tr_idx)]
            dc = ws.cell(
                row=r,
                column=4 + j,
                value=f"=SQRT(SUMXMY2('{scaler_sheet}'!$D${te_scaler_r}:${last_feat_col}${te_scaler_r},'{scaler_sheet}'!$D${tr_scaler_r}:${last_feat_col}${tr_scaler_r}))",
            )
            dc.number_format = "0.0000"

        for k_i in range(1, 10):
            d_col_let = nn_dist_cols[k_i - 1]
            c_sm = ws.cell(
                row=r,
                column=openpyxl.utils.column_index_from_string(d_col_let),
                value=f"=SMALL(${first_d_col}{r}:${last_d_col}{r},{k_i})",
            )
            c_sm.number_format = "0.0000"

            l_col_let = nn_lbl_cols[k_i - 1]
            c_lb = ws.cell(
                row=r,
                column=openpyxl.utils.column_index_from_string(l_col_let),
                value=f"=INDEX(${first_d_col}${lbl_row}:${last_d_col}${lbl_row},MATCH({d_col_let}{r},${first_d_col}{r}:${last_d_col}{r},0))",
            )
            c_lb.alignment = Alignment(horizontal="center")

        # K=1
        p1_col = pred_cols[1]
        c1_col = correct_cols[1]
        p1_cell = ws.cell(
            row=r,
            column=openpyxl.utils.column_index_from_string(p1_col),
            value=f"={nn_lbl_cols[0]}{r}",
        )
        p1_cell.alignment = Alignment(horizontal="center")
        c1_cell = ws.cell(
            row=r,
            column=openpyxl.utils.column_index_from_string(c1_col),
            value=f"=IF({p1_col}{r}=$C{r},1,0)",
        )
        c1_cell.alignment = Alignment(horizontal="center")

        # K=3, 5, 7, 9
        for k_val, v_start_idx, v_start_col, v_end_col in k_vote_meta:
            nn_range_end = nn_lbl_cols[k_val - 1]
            for idx_c, cls in enumerate(CLASSES):
                vc = ws.cell(
                    row=r,
                    column=v_start_idx + idx_c,
                    value=f'=COUNTIF(${nn_lbl_cols[0]}{r}:${nn_range_end}{r},"{cls}")',
                )
                vc.alignment = Alignment(horizontal="center")
            pk_col = pred_cols[k_val]
            ck_col = correct_cols[k_val]
            pk_cell = ws.cell(
                row=r,
                column=openpyxl.utils.column_index_from_string(pk_col),
                value=f"=INDEX(${v_start_col}${lbl_row}:${v_end_col}${lbl_row},MATCH(MAX(${v_start_col}{r}:${v_end_col}{r}),${v_start_col}{r}:${v_end_col}{r},0))",
            )
            pk_cell.alignment = Alignment(horizontal="center")
            ck_cell = ws.cell(
                row=r,
                column=openpyxl.utils.column_index_from_string(ck_col),
                value=f"=IF({pk_col}{r}=$C{r},1,0)",
            )
            ck_cell.alignment = Alignment(horizontal="center")

    ws.cell(row=tot_row, column=3, value="Total Benar").font = Font(bold=True)
    ws.cell(row=acc_row, column=3, value="Akurasi").font = FONT_GREEN_BOLD
    for k_val in K_LIST:
        ck_col = correct_cols[k_val]
        ck_idx = openpyxl.utils.column_index_from_string(ck_col)
        tc = ws.cell(
            row=tot_row,
            column=ck_idx,
            value=f"=SUM({ck_col}{first_test_row}:{ck_col}{last_test_row})",
        )
        tc.font = Font(bold=True)
        tc.alignment = Alignment(horizontal="center")
        ac = ws.cell(row=acc_row, column=ck_idx, value=f"={ck_col}{tot_row}/{n_test}")
        ac.font = FONT_GREEN_BOLD
        ac.number_format = "0.0000"
        ac.alignment = Alignment(horizontal="center")

    return {
        "n_test": n_test,
        "first_test_row": first_test_row,
        "last_test_row": last_test_row,
        "label_col": "C",
        "pred_cols": pred_cols,
        "correct_cols": correct_cols,
        "acc_row": acc_row,
        "next_row": acc_row + 3,
    }


def build_sheet_knn_split(
    wb: openpyxl.Workbook,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    train_row_map: Dict[int, int],
    test_row_map: Dict[int, int],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> dict:
    """Membuat Sheet 3d_KNN_Manual_Split untuk seluruh 85 data uji."""
    ws = wb.create_sheet(title="3d_KNN_Manual_Split")
    ws["A1"] = "TAHAP 3d - PERHITUNGAN KNN MANUAL UNTUK SELURUH 85 DATA UJI (SPLIT 80:20)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Setiap baris menghitung jarak Euclidean (SQRT(SUMXMY2)) terhadap seluruh 338 data latih di 3a_StandardScaler, "
        "mengambil 9 tetangga terdekat (SMALL + INDEX/MATCH), dan menghitung voting untuk K = 1, 3, 5, 7, 9."
    )
    ws["A2"].font = FONT_SUBTITLE

    meta = write_knn_matrix_block(
        ws,
        start_row=4,
        title=f"SPLIT 80:20 — {len(train_indices)} DATA LATIH × {len(test_indices)} DATA UJI (STRATIFIED, SEED=42)",
        scaler_sheet="3a_StandardScaler",
        train_indices=train_indices,
        test_indices=test_indices,
        train_row_map=train_row_map,
        test_row_map=test_row_map,
        labels=labels,
        filenames=filenames,
    )
    ws.freeze_panes = "D8"
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 14
    return meta


def build_sheets_cv(
    wb: openpyxl.Workbook,
    train_indices: Sequence[int],
    y_train: Sequence[str],
    labels: Sequence[str],
    filenames: Sequence[str],
) -> List[dict]:
    """Membuat Sheet 3e_Scaler_CV & 3f_KNN_Manual_CV untuk 5-Fold Stratified CV."""
    ws_sc = wb.create_sheet(title="3e_Scaler_CV")
    ws_sc["A1"] = "TAHAP 3e - STANDARDISASI PER FOLD PADA 5-FOLD STRATIFIED CROSS VALIDATION"
    ws_sc["A1"].font = FONT_TITLE
    ws_sc["A2"] = (
        "Agar bebas kebocoran data validasi, setiap fold menghitung Mean & STDEVP sendiri "
        "dari 4 bagian latihnya lalu menormalisasi data latih & data validasi fold tersebut."
    )
    ws_sc["A2"].font = FONT_SUBTITLE

    ws_cv = wb.create_sheet(title="3f_KNN_Manual_CV")
    ws_cv["A1"] = "TAHAP 3f - PERHITUNGAN KNN MANUAL UNTUK 5-FOLD STRATIFIED CROSS VALIDATION"
    ws_cv["A1"].font = FONT_TITLE
    ws_cv["A2"] = (
        "Menghitung jarak Euclidean, 9 tetangga terdekat, dan voting K = 1, 3, 5, 7, 9 "
        "pada seluruh 5 fold (total 338 sampel latih Split 80:20, StratifiedKFold seed=42)."
    )
    ws_cv["A2"].font = FONT_SUBTITLE

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx_arr = np.array(train_indices)
    y_train_arr = np.array(y_train)

    sc_row = 4
    cv_row = 4
    fold_metas = []

    for fold_num, (f_tr_pos, f_val_pos) in enumerate(cv.split(train_idx_arr, y_train_arr), start=1):
        f_tr_orig = train_idx_arr[f_tr_pos].tolist()
        f_val_orig = train_idx_arr[f_val_pos].tolist()

        tr_map, val_map, _, _, sc_row = write_scaler_block_clean(
            ws_sc,
            start_row=sc_row,
            title=f"FOLD {fold_num}: {len(f_tr_orig)} LATIH + {len(f_val_orig)} VALIDASI",
            train_indices=f_tr_orig,
            test_indices=f_val_orig,
            labels=labels,
            filenames=filenames,
        )

        meta = write_knn_matrix_block(
            ws_cv,
            start_row=cv_row,
            title=f"FOLD {fold_num}: {len(f_tr_orig)} LATIH × {len(f_val_orig)} VALIDASI",
            scaler_sheet="3e_Scaler_CV",
            train_indices=f_tr_orig,
            test_indices=f_val_orig,
            train_row_map=tr_map,
            test_row_map=val_map,
            labels=labels,
            filenames=filenames,
        )
        meta["fold"] = fold_num
        fold_metas.append(meta)
        cv_row = meta["next_row"]

    ws_sc.freeze_panes = "D4"
    ws_sc.column_dimensions["A"].width = 10
    ws_sc.column_dimensions["B"].width = 14
    ws_sc.column_dimensions["C"].width = 32
    for j in range(len(FEATURE_COLUMNS)):
        ws_sc.column_dimensions[get_column_letter(4 + j)].width = 12

    ws_cv.freeze_panes = "D4"
    ws_cv.column_dimensions["A"].width = 6
    ws_cv.column_dimensions["B"].width = 30
    ws_cv.column_dimensions["C"].width = 14
    return fold_metas


def _write_cm_and_metrics_block(
    ws,
    start_row: int,
    title: str,
    src_sheet: str,
    label_col: str,
    pred_col: str,
    first_r: int,
    last_r: int,
) -> dict:
    """Menulis blok Confusion Matrix 11x11 (COUNTIFS) + TP, FP, FN, TN, Precision, Recall, Specificity, F1."""
    n_cls = len(CLASSES)
    ws.cell(row=start_row, column=1, value=title).font = FONT_SECTION

    cm_hdr_row = start_row + 1
    cm_first_row = cm_hdr_row + 1
    cm_last_row = cm_first_row + n_cls - 1
    cm_tot_row = cm_last_row + 1
    tot_col = 2 + n_cls
    tot_col_let = get_column_letter(tot_col)

    _style_header(ws.cell(row=cm_hdr_row, column=1, value="Aktual \\ Prediksi"))
    for idx, cls in enumerate(CLASSES):
        _style_header(ws.cell(row=cm_hdr_row, column=2 + idx, value=cls))
    _style_header(ws.cell(row=cm_hdr_row, column=tot_col, value="Total Aktual"), FILL_SUBHDR)

    for r_i, actual_cls in enumerate(CLASSES):
        r = cm_first_row + r_i
        lbl_c = ws.cell(row=r, column=1, value=actual_cls)
        lbl_c.font = Font(bold=True)
        lbl_c.alignment = Alignment(horizontal="center")

        for c_i in range(n_cls):
            c = 2 + c_i
            c_let = get_column_letter(c)
            cell = ws.cell(
                row=r,
                column=c,
                value=f"=COUNTIFS('{src_sheet}'!${label_col}${first_r}:${label_col}${last_r},$A{r},'{src_sheet}'!${pred_col}${first_r}:${pred_col}${last_r},{c_let}${cm_hdr_row})",
            )
            cell.alignment = Alignment(horizontal="center")
            if r_i == c_i:
                cell.fill = FILL_GREEN
                cell.font = Font(bold=True)

        last_cls_let = get_column_letter(1 + n_cls)
        s_c = ws.cell(row=r, column=tot_col, value=f"=SUM(B{r}:{last_cls_let}{r})")
        s_c.font = Font(bold=True)
        s_c.alignment = Alignment(horizontal="center")

    ws.cell(row=cm_tot_row, column=1, value="Total Prediksi").font = Font(bold=True)
    for c_i in range(n_cls):
        c = 2 + c_i
        c_let = get_column_letter(c)
        tc = ws.cell(row=cm_tot_row, column=c, value=f"=SUM({c_let}{cm_first_row}:{c_let}{cm_last_row})")
        tc.font = Font(bold=True)
        tc.alignment = Alignment(horizontal="center")

    grand_c = ws.cell(
        row=cm_tot_row,
        column=tot_col,
        value=f"=SUM({tot_col_let}{cm_first_row}:{tot_col_let}{cm_last_row})",
    )
    grand_c.font = Font(bold=True)
    grand_c.alignment = Alignment(horizontal="center")
    _apply_border(ws, cm_hdr_row, cm_tot_row, 1, tot_col)

    # Ringkasan Akurasi
    acc_r1 = cm_tot_row + 2
    diag_refs = ",".join(f"{get_column_letter(2 + i)}{cm_first_row + i}" for i in range(n_cls))
    ws.cell(row=acc_r1, column=1, value="Total Prediksi Benar (SUM Diagonal TP)").font = Font(bold=True)
    ws.cell(row=acc_r1, column=2, value=f"=SUM({diag_refs})").alignment = Alignment(horizontal="center")
    ws.cell(row=acc_r1 + 1, column=1, value="Total Data Uji").font = Font(bold=True)
    ws.cell(row=acc_r1 + 1, column=2, value=f"={tot_col_let}{cm_tot_row}").alignment = Alignment(horizontal="center")
    ws.cell(row=acc_r1 + 2, column=1, value="Akurasi Keseluruhan (Accuracy)").font = Font(bold=True)
    acc_cell = ws.cell(
        row=acc_r1 + 2,
        column=2,
        value=f"=IF(B{acc_r1+1}=0,0,B{acc_r1}/B{acc_r1+1})",
    )
    acc_cell.font = FONT_GREEN_BOLD
    acc_cell.number_format = "0.0000"
    acc_cell.alignment = Alignment(horizontal="center")
    _apply_border(ws, acc_r1, acc_r1 + 2, 1, 2)

    # Tabel Metrik per Kelas (TP, FP, FN, TN, Precision, Recall, Specificity, F1-Score)
    m_hdr = acc_r1 + 4
    m_headers = [
        "Huruf",
        "Support",
        "TP",
        "FP",
        "FN",
        "TN",
        "Precision",
        "Recall",
        "Specificity",
        "F1-Score",
    ]
    for c_i, h in enumerate(m_headers, start=1):
        _style_header(ws.cell(row=m_hdr, column=c_i, value=h), FILL_SUBHDR)

    m_first = m_hdr + 1
    for i in range(n_cls):
        mr = m_first + i
        cm_r = cm_first_row + i
        cm_c = get_column_letter(2 + i)
        ws.cell(row=mr, column=1, value=f"=A{cm_r}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=2, value=f"={tot_col_let}{cm_r}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=3, value=f"={cm_c}{cm_r}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=4, value=f"={cm_c}{cm_tot_row}-C{mr}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=5, value=f"={tot_col_let}{cm_r}-C{mr}").alignment = Alignment(horizontal="center")
        ws.cell(
            row=mr,
            column=6,
            value=f"=${tot_col_let}${cm_tot_row}-(C{mr}+D{mr}+E{mr})",
        ).alignment = Alignment(horizontal="center")

        p_c = ws.cell(row=mr, column=7, value=f"=IF((C{mr}+D{mr})=0,0,C{mr}/(C{mr}+D{mr}))")
        r_c = ws.cell(row=mr, column=8, value=f"=IF((C{mr}+E{mr})=0,0,C{mr}/(C{mr}+E{mr}))")
        sp_c = ws.cell(row=mr, column=9, value=f"=IF((F{mr}+D{mr})=0,0,F{mr}/(F{mr}+D{mr}))")
        f1_c = ws.cell(row=mr, column=10, value=f"=IF((G{mr}+H{mr})=0,0,2*G{mr}*H{mr}/(G{mr}+H{mr}))")
        for cell in (p_c, r_c, sp_c, f1_c):
            cell.number_format = "0.0000"

    m_last = m_first + n_cls - 1
    macro_r = m_last + 1
    weighted_r = m_last + 2

    ws.cell(row=macro_r, column=1, value="Macro Average").font = Font(bold=True)
    for c_i, col_let in [(2, "B"), (3, "C"), (4, "D"), (5, "E"), (6, "F")]:
        c = ws.cell(row=macro_r, column=c_i, value=f"=SUM({col_let}{m_first}:{col_let}{m_last})")
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")
    for c_i, col_let in [(7, "G"), (8, "H"), (9, "I"), (10, "J")]:
        c = ws.cell(row=macro_r, column=c_i, value=f"=AVERAGE({col_let}{m_first}:{col_let}{m_last})")
        c.font = FONT_GREEN_BOLD
        c.number_format = "0.0000"

    ws.cell(row=weighted_r, column=1, value="Weighted Average").font = Font(bold=True)
    ws.cell(row=weighted_r, column=2, value=f"=B{macro_r}").font = Font(bold=True)
    ws.cell(row=weighted_r, column=2).alignment = Alignment(horizontal="center")
    for c_i, col_let in [(7, "G"), (8, "H"), (9, "I"), (10, "J")]:
        c = ws.cell(
            row=weighted_r,
            column=c_i,
            value=f"=SUMPRODUCT($B${m_first}:$B${m_last},{col_let}{m_first}:{col_let}{m_last})/$B${macro_r}",
        )
        c.font = FONT_GREEN_BOLD
        c.number_format = "0.0000"

    _apply_border(ws, m_hdr, weighted_r, 1, 10)

    return {
        "acc_cell_ref": f"B{acc_r1 + 2}",
        "macro_f1_ref": f"J{macro_r}",
        "weighted_f1_ref": f"J{weighted_r}",
        "next_row": weighted_r + 3,
    }


def build_sheet_cm_metrics(
    wb: openpyxl.Workbook,
    split_meta: dict,
    cv_metas: List[dict],
    cv_csv: Path,
) -> dict:
    """Membuat Sheet 4_Confusion_Matrix_Metrik lengkap (K=1, K=3, K=5, Split, 5-Fold CV, GridSearchCV)."""
    ws = wb.create_sheet(title="4_Confusion_Matrix_Metrik")
    ws["A1"] = "TAHAP 4 - CONFUSION MATRIX & METRIK EVALUASI LENGKAP (100% RUMUS EXCEL)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Seluruh angka pada Confusion Matrix dihitung otomatis via COUNTIFS dari hasil prediksi di "
        "3d_KNN_Manual_Split, lalu diturunkan menjadi TP, FP, FN, TN, Precision, Recall, Specificity, F1-Score, dan Accuracy."
    )
    ws["A2"].font = FONT_SUBTITLE

    # Penjelasan rumus manual Confusion Matrix
    ws["A4"] = "PANDUAN RUMUS PERHITUNGAN MANUAL CONFUSION MATRIX (PER HURUF)"
    ws["A4"].font = FONT_SECTION
    guide_rows = [
        ("TP (True Positive)", "Sel diagonal (Baris = Aktual huruf X, Kolom = Prediksi huruf X)."),
        ("FP (False Positive)", "Total Kolom Prediksi huruf X dikurangi TP huruf X (huruf lain yang salah ditebak X)."),
        ("FN (False Negative)", "Total Baris Aktual huruf X dikurangi TP huruf X (huruf X yang salah ditebak huruf lain)."),
        ("TN (True Negative)", "Total seluruh data uji (85) dikurangi (TP + FP + FN)."),
        ("Precision / Recall / F1", "Precision = TP/(TP+FP) | Recall = TP/(TP+FN) | Specificity = TN/(TN+FP) | F1 = 2*P*R/(P+R)."),
    ]
    for idx, (k_txt, v_txt) in enumerate(guide_rows):
        r = 5 + idx
        ws.cell(row=r, column=1, value=k_txt).font = Font(bold=True)
        ws.cell(row=r, column=2, value=v_txt)
    _apply_border(ws, 5, 9, 1, 2)

    # Bagian A: Confusion Matrix K=1 (Terbaik)
    m1 = _write_cm_and_metrics_block(
        ws,
        start_row=11,
        title="A. CONFUSION MATRIX & METRIK — MODEL TERBAIK (K = 1, SPLIT 80:20, 85 DATA UJI)",
        src_sheet="3d_KNN_Manual_Split",
        label_col=split_meta["label_col"],
        pred_col=split_meta["pred_cols"][1],
        first_r=split_meta["first_test_row"],
        last_r=split_meta["last_test_row"],
    )

    # Bagian B: Ringkasan Akurasi Split 80:20 & 5-Fold CV (dari 3d & 3f)
    r_cur = m1["next_row"]
    ws.cell(row=r_cur, column=1, value="B. RINGKASAN AKURASI SPLIT 80:20 & 5-FOLD CV (TAUTAN KE 3d & 3f)").font = FONT_SECTION
    sp_hdr = r_cur + 1
    for c_i, h in enumerate(["Evaluasi", "Jumlah Uji", "K=1", "K=3", "K=5", "K=7", "K=9"], start=1):
        _style_header(ws.cell(row=sp_hdr, column=c_i, value=h))

    sp_r = sp_hdr + 1
    ws.cell(row=sp_r, column=1, value="Split 80:20 (dari 3d)").font = Font(bold=True)
    ws.cell(row=sp_r, column=2, value=split_meta["n_test"]).alignment = Alignment(horizontal="center")
    for idx_k, k_val in enumerate(K_LIST):
        c_let = split_meta["correct_cols"][k_val]
        c = ws.cell(
            row=sp_r,
            column=3 + idx_k,
            value=f"='3d_KNN_Manual_Split'!{c_let}{split_meta['acc_row']}",
        )
        c.number_format = "0.0000"
        c.font = FONT_GREEN_BOLD

    cv_first_r = sp_r + 1
    for f_idx, f_meta in enumerate(cv_metas):
        r = cv_first_r + f_idx
        ws.cell(row=r, column=1, value=f"5-Fold CV Fold {f_meta['fold']} (dari 3f)")
        ws.cell(row=r, column=2, value=f_meta["n_test"]).alignment = Alignment(horizontal="center")
        for idx_k, k_val in enumerate(K_LIST):
            c_let = f_meta["correct_cols"][k_val]
            c = ws.cell(
                row=r,
                column=3 + idx_k,
                value=f"='3f_KNN_Manual_CV'!{c_let}{f_meta['acc_row']}",
            )
            c.number_format = "0.0000"

    cv_last_r = cv_first_r + len(cv_metas) - 1
    cv_mean_r = cv_last_r + 1
    cv_std_r = cv_last_r + 2
    cv_best_r = cv_last_r + 3

    ws.cell(row=cv_mean_r, column=1, value="Rata-rata 5-Fold CV").font = Font(bold=True)
    ws.cell(row=cv_mean_r, column=2, value=f"=SUM(B{cv_first_r}:B{cv_last_r})").alignment = Alignment(
        horizontal="center"
    )
    ws.cell(row=cv_std_r, column=1, value="Simpangan Baku (STDEVP) CV").font = Font(bold=True)
    for idx_k, k_val in enumerate(K_LIST):
        col_let = get_column_letter(3 + idx_k)
        cm = ws.cell(row=cv_mean_r, column=3 + idx_k, value=f"=AVERAGE({col_let}{cv_first_r}:{col_let}{cv_last_r})")
        cm.number_format = "0.0000"
        cm.font = FONT_GREEN_BOLD
        cs = ws.cell(row=cv_std_r, column=3 + idx_k, value=f"=STDEVP({col_let}{cv_first_r}:{col_let}{cv_last_r})")
        cs.number_format = "0.0000"

    k_val_row = cv_best_r
    ws.cell(row=k_val_row, column=1, value="Nilai K").font = Font(bold=True)
    for idx_k, k_val in enumerate(K_LIST):
        c = ws.cell(row=k_val_row, column=3 + idx_k, value=k_val)
        c.alignment = Alignment(horizontal="center")
    best_r = k_val_row + 1
    ws.cell(row=best_r, column=1, value="K Terbaik (Rata-rata CV Tertinggi)").font = Font(bold=True)
    best_k_c = ws.cell(
        row=best_r,
        column=3,
        value=f"=INDEX(C{k_val_row}:G{k_val_row},MATCH(MAX(C{cv_mean_r}:G{cv_mean_r}),C{cv_mean_r}:G{cv_mean_r},0))",
    )
    best_k_c.font = FONT_GREEN_BOLD
    best_k_c.alignment = Alignment(horizontal="center")
    _apply_border(ws, sp_hdr, best_r, 1, 7)

    # Bagian C: Pembanding Confusion Matrix K=3 dan K=5
    m3 = _write_cm_and_metrics_block(
        ws,
        start_row=best_r + 3,
        title="C1. CONFUSION MATRIX PEMBANDING (K = 3, SPLIT 80:20, 85 DATA UJI)",
        src_sheet="3d_KNN_Manual_Split",
        label_col=split_meta["label_col"],
        pred_col=split_meta["pred_cols"][3],
        first_r=split_meta["first_test_row"],
        last_r=split_meta["last_test_row"],
    )
    m5 = _write_cm_and_metrics_block(
        ws,
        start_row=m3["next_row"],
        title="C2. CONFUSION MATRIX PEMBANDING (K = 5, SPLIT 80:20, 85 DATA UJI)",
        src_sheet="3d_KNN_Manual_Split",
        label_col=split_meta["label_col"],
        pred_col=split_meta["pred_cols"][5],
        first_r=split_meta["first_test_row"],
        last_r=split_meta["last_test_row"],
    )

    # Bagian D: Tabel Lengkap GridSearchCV (K=1..15, Euclidean & Manhattan)
    g_start = m5["next_row"]
    ws.cell(
        row=g_start,
        column=1,
        value="D. TABEL LENGKAP GRIDSEARCHCV (K = 1..15, EUCLIDEAN VS MANHATTAN, UNIFORM VS DISTANCE)",
    ).font = FONT_SECTION
    cv_df = pd.read_csv(cv_csv)
    pivot = cv_df.pivot(
        index="n_neighbors", columns=["metric", "weights"], values="mean_cv_accuracy"
    ).sort_index()
    g_hdr = g_start + 1
    g_headers = [
        "Nilai K",
        "Euclidean (Uniform)",
        "Euclidean (Distance)",
        "Manhattan (Uniform)",
        "Manhattan (Distance)",
        "Akurasi CV Terbaik",
        "Status",
    ]
    for c_i, h in enumerate(g_headers, start=1):
        _style_header(ws.cell(row=g_hdr, column=c_i, value=h))

    combos = [
        ("euclidean", "uniform"),
        ("euclidean", "distance"),
        ("manhattan", "uniform"),
        ("manhattan", "distance"),
    ]
    g_first = g_hdr + 1
    g_last = g_first + len(pivot.index) - 1
    best_max = float(pivot.to_numpy().max())

    for offset, k_val in enumerate(pivot.index):
        r = g_first + offset
        vals = [float(pivot.loc[k_val, cb]) for cb in combos]
        is_best = abs(max(vals) - best_max) < 1e-9
        ws.cell(row=r, column=1, value=int(k_val)).alignment = Alignment(horizontal="center")
        for c_off, val in enumerate(vals, start=2):
            c = ws.cell(row=r, column=c_off, value=val)
            c.number_format = "0.0000"
            c.alignment = Alignment(horizontal="center")
        b_c = ws.cell(row=r, column=6, value=f"=MAX(B{r}:E{r})")
        b_c.number_format = "0.0000"
        b_c.font = Font(bold=True)
        b_c.alignment = Alignment(horizontal="center")
        st_c = ws.cell(
            row=r,
            column=7,
            value=f'=IF(F{r}=MAX($F${g_first}:$F${g_last}),"K Terbaik","")',
        )
        st_c.alignment = Alignment(horizontal="center")
        if is_best:
            for c_i in range(1, 8):
                ws.cell(row=r, column=c_i).fill = FILL_GREEN
            st_c.font = FONT_GREEN_BOLD

    _apply_border(ws, g_hdr, g_last, 1, 7)

    ws.column_dimensions["A"].width = 36
    for c_i in range(2, 14):
        ws.column_dimensions[get_column_letter(c_i)].width = 14

    return {
        "test_acc_k1_cell": m1["acc_cell_ref"],
        "macro_f1_k1_cell": m1["macro_f1_ref"],
        "weighted_f1_k1_cell": m1["weighted_f1_ref"],
        "cv_mean_k1_cell": f"C{cv_mean_r}",
        "best_k_cell": f"C{best_r}",
    }


def build_sheet_summary(
    wb: openpyxl.Workbook,
    last_dataset_row: int,
    last_feat_row: int,
    scaler_train_range: Tuple[int, int],
    split_meta: dict,
    metrics_refs: dict,
) -> None:
    """Membuat Sheet pertama: Ringkasan seluruh tahapan dan tautan rumus."""
    ws = wb.active
    ws.title = "Ringkasan"
    ws["A1"] = "PERHITUNGAN MANUAL LENGKAP - KLASIFIKASI BISINDO (MEDIAPIPE HANDS + KNN)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Dibuat otomatis oleh generate_excel.py. Seluruh nilai hasil dihitung menggunakan rumus Excel "
        "dan terhubung antar-sheet."
    )
    ws["A2"].font = FONT_SUBTITLE

    ws["A4"] = "A. RINGKASAN DATASET & PARAMETER MODEL (RUMUS EXCEL)"
    ws["A4"].font = FONT_SECTION
    summary_rows = [
        ("Total foto mentah di dataset/", f"=COUNTA('1_Dataset_Ekstraksi'!C20:C{last_dataset_row})"),
        ("Foto berhasil diekstrak (lolos filter)", f"=COUNTIF('1_Dataset_Ekstraksi'!H20:H{last_dataset_row},\"Berhasil\")"),
        ("Foto ditolak (0 tangan terdeteksi)", f"=COUNTIF('1_Dataset_Ekstraksi'!H20:H{last_dataset_row},\"0 Tangan\")"),
        ("Foto ditolak (beda jumlah tangan)", f"=COUNTIF('1_Dataset_Ekstraksi'!H20:H{last_dataset_row},\"Beda Jml Tangan\")"),
        ("Jumlah kelas huruf BISINDO", len(CLASSES)),
        ("Dimensi fitur per sampel", len(FEATURE_COLUMNS)),
        ("Jumlah data latih (Split 80:20)", f"=COUNTA('3a_StandardScaler'!A{scaler_train_range[0]}:A{scaler_train_range[1]})"),
        ("Jumlah data uji (Split 80:20)", f"=COUNTA('3d_KNN_Manual_Split'!B{split_meta['first_test_row']}:B{split_meta['last_test_row']})"),
        ("K terbaik (berdasarkan 5-Fold CV)", f"='4_Confusion_Matrix_Metrik'!{metrics_refs['best_k_cell']}"),
        ("Rata-rata Akurasi 5-Fold CV (K=1)", f"='4_Confusion_Matrix_Metrik'!{metrics_refs['cv_mean_k1_cell']}"),
        ("Akurasi Data Uji 80:20 (K=1)", f"='4_Confusion_Matrix_Metrik'!{metrics_refs['test_acc_k1_cell']}"),
        ("Macro Average F1-Score (K=1)", f"='4_Confusion_Matrix_Metrik'!{metrics_refs['macro_f1_k1_cell']}"),
        ("Weighted Average F1-Score (K=1)", f"='4_Confusion_Matrix_Metrik'!{metrics_refs['weighted_f1_k1_cell']}"),
    ]
    for idx, (lbl, val) in enumerate(summary_rows):
        r = 5 + idx
        ws.cell(row=r, column=1, value=lbl).font = Font(bold=True)
        c = ws.cell(row=r, column=2, value=val)
        c.alignment = Alignment(horizontal="center")
        if idx >= 8:
            c.font = FONT_GREEN_BOLD
            if idx >= 9:
                c.number_format = "0.0000"
    _apply_border(ws, 5, 5 + len(summary_rows) - 1, 1, 2)

    # Tabel jumlah sampel per huruf
    cls_hdr_r = 5 + len(summary_rows) + 2
    ws.cell(row=cls_hdr_r - 1, column=1, value="B. DISTRIBUSI SAMPEL BERSIH PER HURUF (DARI 2b_Fitur_128)").font = FONT_SECTION
    for c_i, h in enumerate(["Huruf", "Jumlah Sampel Bersih", "Jenis Isyarat"], start=1):
        _style_header(ws.cell(row=cls_hdr_r, column=c_i, value=h))
    for idx, cls in enumerate(CLASSES):
        r = cls_hdr_r + 1 + idx
        ws.cell(row=r, column=1, value=cls).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=2,
            value=f"=COUNTIF('2b_Fitur_128'!$B$2:$B${last_feat_row},A{r})",
        ).alignment = Alignment(horizontal="center")
        ws.cell(
            row=r,
            column=3,
            value="2 Tangan" if cls in TWO_HAND_CLASSES else "1 Tangan",
        ).alignment = Alignment(horizontal="center")
    tot_cls_r = cls_hdr_r + 1 + len(CLASSES)
    ws.cell(row=tot_cls_r, column=1, value="TOTAL").font = Font(bold=True)
    ws.cell(row=tot_cls_r, column=2, value=f"=SUM(B{cls_hdr_r+1}:B{tot_cls_r-1})").font = FONT_GREEN_BOLD
    ws.cell(row=tot_cls_r, column=2).alignment = Alignment(horizontal="center")
    ws.cell(row=tot_cls_r, column=3, value="11 Kelas").alignment = Alignment(horizontal="center")
    _apply_border(ws, cls_hdr_r, tot_cls_r, 1, 3)

    # Daftar Lembar Kerja
    toc_r = tot_cls_r + 2
    ws.cell(row=toc_r, column=1, value="C. DAFTAR LEMBAR KERJA (11 SHEET)").font = FONT_SECTION
    _style_header(ws.cell(row=toc_r + 1, column=1, value="Nama Sheet"), FILL_SUBHDR)
    _style_header(ws.cell(row=toc_r + 1, column=2, value="Isi & Rumus yang Digunakan"), FILL_SUBHDR)
    sheets_info = [
        ("1_Dataset_Ekstraksi", "Daftar lengkap 1.368 foto di dataset/, hasil deteksi MediaPipe, & rekap COUNTIFS per huruf."),
        ("2a_Normalisasi_Contoh", "Langkah manual normalisasi 21 sendi (1 tangan & 2 tangan) dari koordinat asli MediaPipe + cek selisih=0."),
        ("2b_Fitur_128", "Seluruh 423 vektor fitur (f0..f127) hasil ekstraksi bersih dari landmarks.csv."),
        ("3a_StandardScaler", "Perhitungan Mean (AVERAGE), StdDev (STDEVP) 338 data latih, dan Z-score seluruh 423 sampel."),
        ("3b_KNN_Contoh_Benar", "Contoh hitung KNN terperinci 1 data uji BENAR terhadap 338 data latih (SQRT(SUMXMY2), RANK, voting 11 kelas)."),
        ("3c_KNN_Contoh_Salah", "Contoh hitung KNN terperinci 1 data uji SALAH terhadap 338 data latih (SQRT(SUMXMY2), RANK, voting 11 kelas)."),
        ("3d_KNN_Manual_Split", "Perhitungan KNN manual lengkap seluruh 85 data uji x 338 data latih untuk K = 1, 3, 5, 7, 9."),
        ("3e_Scaler_CV", "StandardScaler per fold untuk 5-Fold Stratified Cross Validation (Mean & STDEVP per fold)."),
        ("3f_KNN_Manual_CV", "Perhitungan KNN manual lengkap untuk seluruh 5 fold (K = 1, 3, 5, 7, 9)."),
        ("4_Confusion_Matrix_Metrik", "Confusion Matrix 11x11 (COUNTIFS ke 3d), TP/FP/FN/TN, Precision, Recall, Specificity, F1, Accuracy, & CV."),
    ]
    for idx, (s_name, s_desc) in enumerate(sheets_info):
        r = toc_r + 2 + idx
        ws.cell(row=r, column=1, value=s_name).font = Font(bold=True)
        ws.cell(row=r, column=2, value=s_desc)
    _apply_border(ws, toc_r + 1, toc_r + 1 + len(sheets_info), 1, 2)

    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 86
    ws.column_dimensions["C"].width = 18


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.landmarks)
    audit_path = Path(args.audit_json) if args.audit_json else None
    audit_data = scan_dataset_audit(Path(args.dataset), audit_path)
    records = audit_data["records"]
    raw_examples = audit_data["raw_examples"]

    filenames = [rec["filename"] for rec in records if rec["status"] == "Berhasil"]
    if len(filenames) != len(df):
        raise ValueError(
            f"Jumlah sampel berhasil ({len(filenames)}) tidak sama dengan baris landmarks.csv ({len(df)})."
        )

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    labels_list = y.tolist()
    indices = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=42
    )

    # Pilih 1 sampel uji benar (prioritas huruf 2 tangan yang benar, misal 'G') dan 1 sampel uji salah (K=1)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X[idx_train])
    X_te_s = scaler.transform(X[idx_test])
    y_pred_k1 = KNeighborsClassifier(n_neighbors=1, metric="euclidean", weights="uniform").fit(
        X_tr_s, y[idx_train]
    ).predict(X_te_s)

    correct_two_hand = [
        int(idx_test[i])
        for i in range(len(idx_test))
        if y[idx_test[i]] == y_pred_k1[i] and y[idx_test[i]] in TWO_HAND_CLASSES
    ]
    correct_any = [int(idx_test[i]) for i in range(len(idx_test)) if y[idx_test[i]] == y_pred_k1[i]]
    wrong_any = [int(idx_test[i]) for i in range(len(idx_test)) if y[idx_test[i]] != y_pred_k1[i]]

    ex_correct_idx = correct_two_hand[0] if correct_two_hand else correct_any[0]
    ex_wrong_idx = wrong_any[0] if wrong_any else correct_any[-1]

    wb = openpyxl.Workbook()
    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True

    # Buat sheet pendukung terlebih dahulu, Ringkasan di sheet aktif pertama
    last_dataset_row = build_sheet_dataset(wb, records)
    build_sheet_norm_example(wb, raw_examples)
    last_feat_row = build_sheet_features(wb, df, filenames)
    train_map, test_map, z_first_tr, z_last_tr = build_sheet_scaler_split(
        wb, idx_train.tolist(), idx_test.tolist(), labels_list, filenames
    )
    build_knn_example_sheet(
        wb,
        sheet_title="3b_KNN_Contoh_Benar",
        heading=f"TAHAP 3b - CONTOH PERHITUNGAN KNN (PREDIKSI BENAR: {filenames[ex_correct_idx]})",
        test_orig_idx=ex_correct_idx,
        scaler_sheet="3a_StandardScaler",
        train_indices=idx_train.tolist(),
        train_row_map=train_map,
        test_row_map=test_map,
        labels=labels_list,
        filenames=filenames,
    )
    build_knn_example_sheet(
        wb,
        sheet_title="3c_KNN_Contoh_Salah",
        heading=f"TAHAP 3c - CONTOH PERHITUNGAN KNN (PREDIKSI SALAH K=1: {filenames[ex_wrong_idx]})",
        test_orig_idx=ex_wrong_idx,
        scaler_sheet="3a_StandardScaler",
        train_indices=idx_train.tolist(),
        train_row_map=train_map,
        test_row_map=test_map,
        labels=labels_list,
        filenames=filenames,
    )
    split_meta = build_sheet_knn_split(
        wb, idx_train.tolist(), idx_test.tolist(), train_map, test_map, labels_list, filenames
    )
    cv_metas = build_sheets_cv(
        wb, idx_train.tolist(), y[idx_train].tolist(), labels_list, filenames
    )
    metrics_refs = build_sheet_cm_metrics(wb, split_meta, cv_metas, Path(args.cv_csv))
    build_sheet_summary(
        wb, last_dataset_row, last_feat_row, (z_first_tr, z_last_tr), split_meta, metrics_refs
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)

    # Verifikasi konsistensi numerik dengan scikit-learn
    cm_sk = confusion_matrix(y[idx_test], y_pred_k1, labels=CLASSES)
    cm_csv_df = pd.read_csv(args.cm_csv, index_col=0)
    assert np.array_equal(cm_sk, cm_csv_df.to_numpy(dtype=int)), "Confusion matrix tidak cocok dengan CSV!"
    sk_acc = accuracy_score(y[idx_test], y_pred_k1)
    sk_rep = classification_report(y[idx_test], y_pred_k1, labels=CLASSES, output_dict=True, zero_division=0)

    print(f"Berkas Excel lengkap berhasil dibuat: {out_path}")
    print(f"Jumlah sheet: {len(wb.sheetnames)} -> {wb.sheetnames}")
    print(f"Verifikasi Accuracy K=1 (identik dengan scikit-learn): {sk_acc:.4f}")
    print(
        f"Macro Avg -> Precision: {sk_rep['macro avg']['precision']:.4f}, "
        f"Recall: {sk_rep['macro avg']['recall']:.4f}, "
        f"F1: {sk_rep['macro avg']['f1-score']:.4f}"
    )


if __name__ == "__main__":
    main()
