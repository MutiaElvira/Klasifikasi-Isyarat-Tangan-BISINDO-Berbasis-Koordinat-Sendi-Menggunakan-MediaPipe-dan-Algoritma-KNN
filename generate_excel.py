"""Skrip pembuat berkas Excel perhitungan manual KNN dan metrik evaluasi."""

import argparse
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from features import CLASSES, FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Buat berkas Excel perhitungan manual KNN dan metrik evaluasi."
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
        "--output",
        type=str,
        default="output/perhitungan_manual_bisindo.xlsx",
        help="Berkas Excel keluaran (default: output/perhitungan_manual_bisindo.xlsx).",
    )
    return parser.parse_args()


def _style_header(cell, fill_hex: str = "1F4E78") -> None:
    """Memberi gaya header tabel."""
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor=fill_hex)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _apply_border(ws, min_row: int, max_row: int, min_col: int, max_col: int) -> None:
    """Memberi garis tepi tipis pada rentang sel."""
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col):
        for cell in row:
            cell.border = border


def _pick_knn_demo_samples(landmarks_csv: Path):
    """Memilih 5 data latih dan 1 data uji asli (3 fitur) dari split 80/20."""
    df = pd.read_csv(landmarks_csv)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    indices = np.arange(len(df))

    idx_train, idx_test = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=42
    )

    # Gunakan 3 fitur sendi yang mudah dijelaskan:
    # f12 = x ujung jempol, f13 = y ujung jempol, f24 = x ujung telunjuk
    selected_cols = ["f12", "f13", "f24"]
    train_df = df.iloc[idx_train].copy()
    test_df = df.iloc[idx_test].copy()

    # Ambil 1 sampel uji kelas C dan 5 sampel latih (2 kelas C, 2 kelas E, 1 kelas L)
    # yang berdekatan di ruang fitur agar simulasi voting K=3 jelas
    test_sample = test_df[test_df["label"] == "C"].iloc[0]
    c_train = train_df[train_df["label"] == "C"].copy()
    e_train = train_df[train_df["label"] == "E"].copy()
    l_train = train_df[train_df["label"] == "L"].copy()

    def nearest_rows(sub_df: pd.DataFrame, n: int) -> pd.DataFrame:
        diffs = sub_df[selected_cols].to_numpy() - test_sample[selected_cols].to_numpy(dtype=float)
        sub_df = sub_df.assign(_dist=np.linalg.norm(diffs, axis=1))
        return sub_df.sort_values("_dist").head(n)

    chosen_train = pd.concat(
        [nearest_rows(c_train, 2), nearest_rows(e_train, 2), nearest_rows(l_train, 1)],
        ignore_index=False,
    )
    return test_sample, chosen_train, selected_cols


def build_knn_sheet(wb: openpyxl.Workbook, landmarks_csv: Path) -> None:
    """Membuat Sheet 1: Perhitungan KNN manual dengan rumus Excel."""
    ws = wb.active
    ws.title = "Perhitungan KNN"

    test_sample, train_samples, cols = _pick_knn_demo_samples(landmarks_csv)

    ws["A1"] = "SIMULASI PERHITUNGAN MANUAL ALGORITMA KNN (K = 3, JARAK EUCLIDEAN)"
    ws["A1"].font = Font(bold=True, size=13, color="1F4E78")
    ws["A2"] = (
        "Menggunakan 5 data latih dan 1 data uji asli dari landmarks.csv "
        "(3 fitur: f12 = Ujung Jempol X, f13 = Ujung Jempol Y, f24 = Ujung Telunjuk X)"
    )
    ws["A2"].font = Font(italic=True, size=10)

    # Bagian A: Data Uji
    ws["A4"] = "A. DATA UJI (1 Sampel)"
    ws["A4"].font = Font(bold=True, size=11)
    headers_test = ["ID Sampel", "Label Asli", "f12 (Jempol X)", "f13 (Jempol Y)", "f24 (Telunjuk X)"]
    for col_idx, h in enumerate(headers_test, start=1):
        cell = ws.cell(row=5, column=col_idx, value=h)
        _style_header(cell)

    ws.cell(row=6, column=1, value=f"Uji-{int(test_sample.name) + 1}")
    ws.cell(row=6, column=2, value=str(test_sample["label"]))
    for idx, col_name in enumerate(cols, start=3):
        c = ws.cell(row=6, column=idx, value=round(float(test_sample[col_name]), 6))
        c.number_format = "0.000000"
    _apply_border(ws, 5, 6, 1, 5)

    # Bagian B: Data Latih & Jarak Euclidean + RANK
    ws["A8"] = "B. DATA LATIH (5 Sampel), JARAK EUCLIDEAN, DAN PERINGKAT"
    ws["A8"].font = Font(bold=True, size=11)
    headers_train = [
        "ID Sampel",
        "Kelas",
        "f12 (Jempol X)",
        "f13 (Jempol Y)",
        "f24 (Telunjuk X)",
        "Jarak Euclidean",
        "Peringkat (RANK)",
        "Masuk K=3?",
    ]
    for col_idx, h in enumerate(headers_train, start=1):
        cell = ws.cell(row=9, column=col_idx, value=h)
        _style_header(cell)

    for offset, (orig_idx, row_data) in enumerate(train_samples.iterrows()):
        r = 10 + offset
        ws.cell(row=r, column=1, value=f"Latih-{int(orig_idx) + 1}")
        ws.cell(row=r, column=2, value=str(row_data["label"]))
        for c_off, col_name in enumerate(cols, start=3):
            val_cell = ws.cell(row=r, column=c_off, value=round(float(row_data[col_name]), 6))
            val_cell.number_format = "0.000000"

        # Rumus jarak Euclidean memakai SUMXMY2 terhadap sel data uji ($C$6:$E$6)
        dist_cell = ws.cell(row=r, column=6, value=f"=SQRT(SUMXMY2(C{r}:E{r},$C$6:$E$6))")
        dist_cell.number_format = "0.000000"

        # Peringkat jarak terkecil (1 = paling dekat)
        rank_cell = ws.cell(row=r, column=7, value=f"=RANK(F{r},$F$10:$F$14,1)")
        rank_cell.alignment = Alignment(horizontal="center")

        flag_cell = ws.cell(row=r, column=8, value=f'=IF(G{r}<=3,"Ya","Tidak")')
        flag_cell.alignment = Alignment(horizontal="center")

    _apply_border(ws, 9, 14, 1, 8)

    # Bagian C: Voting Mayoritas K=3 dengan COUNTIFS
    ws["A16"] = "C. VOTING MAYORITAS (K = 3)"
    ws["A16"].font = Font(bold=True, size=11)
    headers_vote = ["Kandidat Huruf", "Jumlah Vote (K=3)", "Keterangan"]
    for col_idx, h in enumerate(headers_vote, start=1):
        cell = ws.cell(row=17, column=col_idx, value=h)
        _style_header(cell, fill_hex="2F5597")

    candidates = sorted(train_samples["label"].unique().tolist())
    last_vote_row = 17 + len(candidates)
    for idx, cand in enumerate(candidates):
        r = 18 + idx
        ws.cell(row=r, column=1, value=cand).alignment = Alignment(horizontal="center")
        v_cell = ws.cell(
            row=r,
            column=2,
            value=f'=COUNTIFS($B$10:$B$14,A{r},$G$10:$G$14,"<=3")',
        )
        v_cell.alignment = Alignment(horizontal="center")
        note_cell = ws.cell(
            row=r,
            column=3,
            value=f'=IF(B{r}=MAX($B$18:$B${last_vote_row}),"Pemenang Voting","")',
        )
        note_cell.alignment = Alignment(horizontal="center")

    _apply_border(ws, 17, last_vote_row, 1, 3)

    summary_start = last_vote_row + 2
    ws.cell(row=summary_start, column=1, value="Prediksi Akhir KNN (K=3)").font = Font(bold=True)
    ws.cell(
        row=summary_start,
        column=2,
        value=f"=INDEX(A18:A{last_vote_row},MATCH(MAX(B18:B{last_vote_row}),B18:B{last_vote_row},0))",
    ).font = Font(bold=True, color="006100")
    ws.cell(row=summary_start + 1, column=1, value="Label Sebenarnya").font = Font(bold=True)
    ws.cell(row=summary_start + 1, column=2, value="=B6")
    ws.cell(row=summary_start + 2, column=1, value="Status Prediksi").font = Font(bold=True)
    ws.cell(
        row=summary_start + 2,
        column=2,
        value=f'=IF(B{summary_start}=B{summary_start+1},"BENAR","SALAH")',
    ).font = Font(bold=True)
    _apply_border(ws, summary_start, summary_start + 2, 1, 2)

    widths = [24, 18, 18, 18, 18, 18, 18, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def build_metrics_sheet(wb: openpyxl.Workbook, cm_csv: Path) -> dict:
    """Membuat Sheet 2: Confusion Matrix dan perhitungan metrik evaluasi."""
    ws = wb.create_sheet(title="Perhitungan Metrik")
    cm_df = pd.read_csv(cm_csv, index_col=0)
    labels = list(cm_df.index)
    n_cls = len(labels)
    cm_values = cm_df.to_numpy(dtype=int)

    ws["A1"] = "PERHITUNGAN METRIK EVALUASI MODEL KNN (DATA UJI 20%)"
    ws["A1"].font = Font(bold=True, size=13, color="1F4E78")
    ws["A2"] = "Seluruh metrik Akurasi, TP, FP, FN, Precision, Recall, F1-Score, dan Macro Average memakai rumus Excel."
    ws["A2"].font = Font(italic=True, size=10)

    # Bagian A: Confusion Matrix
    ws["A4"] = "A. CONFUSION MATRIX (Baris = Label Sebenarnya, Kolom = Label Prediksi)"
    ws["A4"].font = Font(bold=True, size=11)

    total_col = 2 + n_cls  # Kolom M jika 11 kelas
    total_col_letter = get_column_letter(total_col)
    total_row = 6 + n_cls  # Baris 17 jika 11 kelas

    _style_header(ws.cell(row=5, column=1, value="Aktual \\ Prediksi"))
    for idx, lbl in enumerate(labels):
        _style_header(ws.cell(row=5, column=2 + idx, value=lbl))
    _style_header(ws.cell(row=5, column=total_col, value="Total Aktual"), fill_hex="2F5597")

    diag_fill = PatternFill("solid", fgColor="E2EFDA")
    for r_idx, lbl in enumerate(labels):
        r = 6 + r_idx
        lbl_cell = ws.cell(row=r, column=1, value=lbl)
        lbl_cell.font = Font(bold=True)
        lbl_cell.alignment = Alignment(horizontal="center")

        for c_idx in range(n_cls):
            c = 2 + c_idx
            cell = ws.cell(row=r, column=c, value=int(cm_values[r_idx, c_idx]))
            cell.alignment = Alignment(horizontal="center")
            if r_idx == c_idx:
                cell.fill = diag_fill
                cell.font = Font(bold=True)

        last_cls_letter = get_column_letter(1 + n_cls)
        sum_cell = ws.cell(row=r, column=total_col, value=f"=SUM(B{r}:{last_cls_letter}{r})")
        sum_cell.font = Font(bold=True)
        sum_cell.alignment = Alignment(horizontal="center")

    ws.cell(row=total_row, column=1, value="Total Prediksi").font = Font(bold=True)
    for c_idx in range(n_cls):
        c = 2 + c_idx
        col_letter = get_column_letter(c)
        cell = ws.cell(row=total_row, column=c, value=f"=SUM({col_letter}6:{col_letter}{total_row-1})")
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")

    grand_cell = ws.cell(
        row=total_row,
        column=total_col,
        value=f"=SUM({total_col_letter}6:{total_col_letter}{total_row-1})",
    )
    grand_cell.font = Font(bold=True)
    grand_cell.alignment = Alignment(horizontal="center")
    _apply_border(ws, 5, total_row, 1, total_col)

    # Bagian B: Akurasi Keseluruhan
    acc_start = total_row + 2
    ws.cell(row=acc_start, column=1, value="B. RINGKASAN AKURASI KESELURUHAN").font = Font(bold=True, size=11)
    diag_refs = ",".join(f"{get_column_letter(2 + i)}{6 + i}" for i in range(n_cls))

    ws.cell(row=acc_start + 1, column=1, value="Total Prediksi Benar (Diagonal TP)").font = Font(bold=True)
    ws.cell(row=acc_start + 1, column=2, value=f"=SUM({diag_refs})")
    ws.cell(row=acc_start + 2, column=1, value="Total Data Uji").font = Font(bold=True)
    ws.cell(row=acc_start + 2, column=2, value=f"={total_col_letter}{total_row}")
    ws.cell(row=acc_start + 3, column=1, value="Akurasi (Accuracy)").font = Font(bold=True)
    acc_cell = ws.cell(
        row=acc_start + 3,
        column=2,
        value=f"=IF(B{acc_start+2}=0,0,B{acc_start+1}/B{acc_start+2})",
    )
    acc_cell.font = Font(bold=True, color="006100")
    acc_cell.number_format = "0.0000"
    _apply_border(ws, acc_start + 1, acc_start + 3, 1, 2)

    # Bagian C: Metrik per huruf
    tbl_start = acc_start + 5
    ws.cell(
        row=tbl_start,
        column=1,
        value="C. METRIK PER HURUF (TP, FP, FN, PRECISION, RECALL, F1-SCORE)",
    ).font = Font(bold=True, size=11)

    header_row = tbl_start + 1
    metric_headers = [
        "Huruf",
        "Support",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1-Score",
    ]
    for c_idx, h in enumerate(metric_headers, start=1):
        _style_header(ws.cell(row=header_row, column=c_idx, value=h))

    first_m_row = header_row + 1
    for i in range(n_cls):
        mr = first_m_row + i
        cm_row = 6 + i
        cm_col = get_column_letter(2 + i)

        ws.cell(row=mr, column=1, value=f"=A{cm_row}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=2, value=f"={total_col_letter}{cm_row}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=3, value=f"={cm_col}{cm_row}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=4, value=f"={cm_col}{total_row}-C{mr}").alignment = Alignment(horizontal="center")
        ws.cell(row=mr, column=5, value=f"={total_col_letter}{cm_row}-C{mr}").alignment = Alignment(horizontal="center")

        p_cell = ws.cell(row=mr, column=6, value=f"=IF((C{mr}+D{mr})=0,0,C{mr}/(C{mr}+D{mr}))")
        r_cell = ws.cell(row=mr, column=7, value=f"=IF((C{mr}+E{mr})=0,0,C{mr}/(C{mr}+E{mr}))")
        f_cell = ws.cell(row=mr, column=8, value=f"=IF((F{mr}+G{mr})=0,0,2*F{mr}*G{mr}/(F{mr}+G{mr}))")
        for c in (p_cell, r_cell, f_cell):
            c.number_format = "0.0000"

    last_m_row = first_m_row + n_cls - 1
    macro_row = last_m_row + 1
    weighted_row = last_m_row + 2

    ws.cell(row=macro_row, column=1, value="Macro Average").font = Font(bold=True)
    ws.cell(row=macro_row, column=2, value=f"=SUM(B{first_m_row}:B{last_m_row})").font = Font(bold=True)
    ws.cell(row=macro_row, column=3, value=f"=SUM(C{first_m_row}:C{last_m_row})").font = Font(bold=True)
    ws.cell(row=macro_row, column=4, value=f"=SUM(D{first_m_row}:D{last_m_row})").font = Font(bold=True)
    ws.cell(row=macro_row, column=5, value=f"=SUM(E{first_m_row}:E{last_m_row})").font = Font(bold=True)
    for col_idx, col_let in [(6, "F"), (7, "G"), (8, "H")]:
        mc = ws.cell(row=macro_row, column=col_idx, value=f"=AVERAGE({col_let}{first_m_row}:{col_let}{last_m_row})")
        mc.font = Font(bold=True)
        mc.number_format = "0.0000"

    ws.cell(row=weighted_row, column=1, value="Weighted Average").font = Font(bold=True)
    ws.cell(row=weighted_row, column=2, value=f"=B{macro_row}").font = Font(bold=True)
    for col_idx, col_let in [(6, "F"), (7, "G"), (8, "H")]:
        wc = ws.cell(
            row=weighted_row,
            column=col_idx,
            value=f"=SUMPRODUCT(B{first_m_row}:B{last_m_row},{col_let}{first_m_row}:{col_let}{last_m_row})/B{macro_row}",
        )
        wc.font = Font(bold=True)
        wc.number_format = "0.0000"

    _apply_border(ws, header_row, weighted_row, 1, 8)

    ws.column_dimensions["A"].width = 32
    for idx in range(2, max(total_col, 8) + 1):
        ws.column_dimensions[get_column_letter(idx)].width = 12

    # Verifikasi konsistensi nilai numerik dengan scikit-learn
    y_true = []
    y_pred = []
    for r_i, actual_lbl in enumerate(labels):
        for c_i, pred_lbl in enumerate(labels):
            cnt = int(cm_values[r_i, c_i])
            y_true.extend([actual_lbl] * cnt)
            y_pred.extend([pred_lbl] * cnt)

    sk_acc = accuracy_score(y_true, y_pred)
    sk_rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {"accuracy": sk_acc, "report": sk_rep, "labels": labels, "cm": cm_values}


def build_k_eval_sheet(wb: openpyxl.Workbook, cv_csv: Path) -> None:
    """Membuat Sheet Evaluasi_Nilai_K dari hasil GridSearchCV (5-fold CV)."""
    ws = wb.create_sheet(title="Evaluasi_Nilai_K")
    cv_df = pd.read_csv(cv_csv)

    ws["A1"] = "PERBANDINGAN AKURASI CROSS-VALIDATION (5-FOLD) UNTUK NILAI K"
    ws["A1"].font = Font(bold=True, size=13, color="1F4E78")
    ws["A2"] = (
        "Hasil asli GridSearchCV pada 80% data latih (338 sampel) "
        "untuk memilih K, metrik jarak, dan pembobotan terbaik."
    )
    ws["A2"].font = Font(italic=True, size=10)

    ws["A4"] = "A. TABEL PERBANDINGAN NILAI K (1, 3, 5, 7, 9, 11, 13, 15)"
    ws["A4"].font = Font(bold=True, size=11)

    headers = [
        "Nilai K",
        "Euclidean (Uniform)",
        "Euclidean (Distance)",
        "Manhattan (Uniform)",
        "Manhattan (Distance)",
        "Akurasi CV Terbaik",
        "Status",
    ]
    for col_idx, h in enumerate(headers, start=1):
        _style_header(ws.cell(row=5, column=col_idx, value=h))

    pivot = cv_df.pivot(
        index="n_neighbors", columns=["metric", "weights"], values="mean_cv_accuracy"
    ).sort_index()
    k_values = list(pivot.index)
    best_max = float(pivot.to_numpy().max())

    combos = [
        ("euclidean", "uniform"),
        ("euclidean", "distance"),
        ("manhattan", "uniform"),
        ("manhattan", "distance"),
    ]
    highlight = PatternFill("solid", fgColor="E2EFDA")

    first_row = 6
    last_row = first_row + len(k_values) - 1
    for offset, k_val in enumerate(k_values):
        r = first_row + offset
        row_vals = [float(pivot.loc[k_val, combo]) for combo in combos]
        is_best = abs(max(row_vals) - best_max) < 1e-9

        k_cell = ws.cell(row=r, column=1, value=int(k_val))
        k_cell.alignment = Alignment(horizontal="center")
        if is_best:
            k_cell.font = Font(bold=True)

        for c_off, val in enumerate(row_vals, start=2):
            c = ws.cell(row=r, column=c_off, value=val)
            c.number_format = "0.0000"
            c.alignment = Alignment(horizontal="center")

        best_cell = ws.cell(row=r, column=6, value=f"=MAX(B{r}:E{r})")
        best_cell.number_format = "0.0000"
        best_cell.font = Font(bold=True)
        best_cell.alignment = Alignment(horizontal="center")

        status_cell = ws.cell(
            row=r,
            column=7,
            value=f'=IF(F{r}=MAX($F${first_row}:$F${last_row}),"K Terbaik","")',
        )
        status_cell.alignment = Alignment(horizontal="center")
        if is_best:
            for col_i in range(1, 8):
                ws.cell(row=r, column=col_i).fill = highlight
            status_cell.font = Font(bold=True, color="006100")

    _apply_border(ws, 5, last_row, 1, 7)

    # Ringkasan pilihan terbaik
    sum_row = last_row + 2
    ws.cell(row=sum_row, column=1, value="B. RINGKASAN PILIHAN K TERBAIK").font = Font(
        bold=True, size=11
    )
    ws.cell(row=sum_row + 1, column=1, value="Nilai K Terbaik").font = Font(bold=True)
    ws.cell(
        row=sum_row + 1,
        column=2,
        value=f"=INDEX(A{first_row}:A{last_row},MATCH(MAX(F{first_row}:F{last_row}),F{first_row}:F{last_row},0))",
    ).font = Font(bold=True, color="006100")

    ws.cell(row=sum_row + 2, column=1, value="Akurasi CV Tertinggi (5-fold)").font = Font(bold=True)
    cv_top = ws.cell(row=sum_row + 2, column=2, value=f"=MAX(F{first_row}:F{last_row})")
    cv_top.number_format = "0.0000"
    cv_top.font = Font(bold=True)

    ws.cell(row=sum_row + 3, column=1, value="Akurasi Data Uji (20%)").font = Font(bold=True)
    test_ref = ws.cell(row=sum_row + 3, column=2, value="='Perhitungan Metrik'!B22")
    test_ref.number_format = "0.0000"
    test_ref.font = Font(bold=True)

    _apply_border(ws, sum_row + 1, sum_row + 3, 1, 2)

    widths = [26, 20, 20, 20, 20, 20, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def build_normalization_sheet(wb: openpyxl.Workbook) -> None:
    """Membuat Sheet Normalisasi Fitur: asal angka kolom f0..f127 dari koordinat mentah."""
    ws = wb.create_sheet(title="Normalisasi Fitur")

    ws["A1"] = "SIMULASI MANUAL: BAGAIMANA KOLOM CSV (f0..f127) DIHASILKAN"
    ws["A1"].font = Font(bold=True, size=13, color="1F4E78")
    ws["A2"] = (
        "Menunjukkan langkah normalisasi dari koordinat mentah MediaPipe menjadi angka di landmarks.csv "
        "(dikurangi titik pergelangan lalu dibagi skala jarak terjauh pada bidang x-y)."
    )
    ws["A2"].font = Font(italic=True, size=10)

    # Bagian A: 1 Tangan
    ws["A4"] = "A. SIMULASI NORMALISASI 1 TANGAN (Contoh 3 Titik Sendi)"
    ws["A4"].font = Font(bold=True, size=11)

    headers_a = [
        "Titik Sendi",
        "x mentah",
        "y mentah",
        "z mentah",
        "x' (x - x0)",
        "y' (y - y0)",
        "z' (z - z0)",
        "Jarak XY",
        "f_x (Akhir)",
        "f_y (Akhir)",
        "f_z (Akhir)",
        "Kolom di CSV",
    ]
    for col_idx, h in enumerate(headers_a, start=1):
        _style_header(ws.cell(row=5, column=col_idx, value=h))

    sample_pts = [
        ("Sendi 0 (Pergelangan)", 0.40, 0.80, 0.00, "f0, f1, f2"),
        ("Sendi 1 (Pangkal Jempol)", 0.46, 0.72, -0.02, "f3, f4, f5"),
        ("Sendi 12 (Ujung Tengah)", 0.52, 0.40, -0.04, "f36, f37, f38"),
    ]
    for idx, (name, x, y, z, csv_cols) in enumerate(sample_pts):
        r = 6 + idx
        ws.cell(row=r, column=1, value=name)
        for c_off, val in enumerate((x, y, z), start=2):
            cell = ws.cell(row=r, column=c_off, value=val)
            cell.number_format = "0.0000"

        # Langkah 1: Kurangi koordinat Sendi 0 ($B$6, $C$6, $D$6)
        for c_off, raw_let in enumerate(("B", "C", "D"), start=5):
            c = ws.cell(row=r, column=c_off, value=f"={raw_let}{r}-${raw_let}$6")
            c.number_format = "0.0000"

        # Langkah 2: Jarak XY dari pergelangan
        d_cell = ws.cell(row=r, column=8, value=f"=SQRT(E{r}^2+F{r}^2)")
        d_cell.number_format = "0.0000"

        # Langkah 3: Bagi dengan Skala ($B$10) -> angka akhir di landmarks.csv
        for c_off, rel_let in enumerate(("E", "F", "G"), start=9):
            fc = ws.cell(row=r, column=c_off, value=f"={rel_let}{r}/$B$10")
            fc.number_format = "0.0000"
            fc.font = Font(bold=True, color="006100")

        ws.cell(row=r, column=12, value=csv_cols).alignment = Alignment(horizontal="center")

    _apply_border(ws, 5, 8, 1, 12)

    ws.cell(row=10, column=1, value="Skala Tangan (MAX Jarak XY)").font = Font(bold=True)
    scale_cell = ws.cell(row=10, column=2, value='=IF(MAX(H6:H8)<1E-6,1,MAX(H6:H8))')
    scale_cell.number_format = "0.0000"
    scale_cell.font = Font(bold=True, color="1F4E78")
    _apply_border(ws, 10, 10, 1, 2)

    # Bagian B: 2 Tangan (f126 & f127)
    ws["A12"] = "B. SIMULASI FITUR f126 & f127 (SELISIH PERGELANGAN 2 TANGAN)"
    ws["A12"].font = Font(bold=True, size=11)
    headers_b = ["Tangan (Urut Kiri -> Kanan)", "x Pergelangan", "y Pergelangan", "Skala Tangan"]
    for col_idx, h in enumerate(headers_b, start=1):
        _style_header(ws.cell(row=13, column=col_idx, value=h), fill_hex="2F5597")

    hands_data = [
        ("Tangan 1 (Kiri di gambar)", 0.30, 0.70, 0.25),
        ("Tangan 2 (Kanan di gambar)", 0.65, 0.72, 0.27),
    ]
    for idx, (h_name, hx, hy, hs) in enumerate(hands_data):
        r = 14 + idx
        ws.cell(row=r, column=1, value=h_name)
        for c_off, val in enumerate((hx, hy, hs), start=2):
            c = ws.cell(row=r, column=c_off, value=val)
            c.number_format = "0.0000"
    _apply_border(ws, 13, 15, 1, 4)

    ws.cell(row=16, column=1, value="Rata-rata Skala (avg_scale)").font = Font(bold=True)
    avg_c = ws.cell(row=16, column=2, value="=AVERAGE(D14:D15)")
    avg_c.number_format = "0.0000"

    ws.cell(row=17, column=1, value="f126 = dx ternormalisasi").font = Font(bold=True)
    dx_c = ws.cell(row=17, column=2, value="=(B15-B14)/B16")
    dx_c.number_format = "0.0000"
    dx_c.font = Font(bold=True, color="006100")

    ws.cell(row=18, column=1, value="f127 = dy ternormalisasi").font = Font(bold=True)
    dy_c = ws.cell(row=18, column=2, value="=(C15-C14)/B16")
    dy_c.number_format = "0.0000"
    dy_c.font = Font(bold=True, color="006100")
    _apply_border(ws, 16, 18, 1, 2)

    # Bagian C: Peta 128 kolom
    ws["A20"] = "C. PETA INDEKS 128 KOLOM FITUR DI landmarks.csv"
    ws["A20"].font = Font(bold=True, size=11)
    for col_idx, h in enumerate(["Rentang Kolom", "Isi Data", "Catatan 1 Tangan vs 2 Tangan"], start=1):
        _style_header(ws.cell(row=21, column=col_idx, value=h))
    map_rows = [
        ("f0 .. f62 (63 kolom)", "21 sendi × (x, y, z) Tangan 1 (Kiri)", "Selalu terisi (sendi ke-i = f{3i}, f{3i+1}, f{3i+2})"),
        ("f63 .. f125 (63 kolom)", "21 sendi × (x, y, z) Tangan 2 (Kanan)", "Diisi 0.0 semua jika huruf 1 tangan (C, E, I, L)"),
        ("f126 .. f127 (2 kolom)", "Selisih pergelangan (dx, dy) / avg_scale", "Diisi 0.0 jika huruf 1 tangan (C, E, I, L)"),
    ]
    for idx, row_vals in enumerate(map_rows):
        r = 22 + idx
        for c_off, val in enumerate(row_vals, start=1):
            ws.cell(row=r, column=c_off, value=val)
    _apply_border(ws, 21, 24, 1, 3)

    widths = [28, 14, 14, 14, 13, 13, 13, 12, 13, 13, 13, 16]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    build_knn_sheet(wb, Path(args.landmarks))
    build_k_eval_sheet(wb, Path(args.cv_csv))
    verify_info = build_metrics_sheet(wb, Path(args.cm_csv))
    build_normalization_sheet(wb)
    wb.save(out_path)

    print(f"Berkas Excel berhasil dibuat: {out_path}")
    print(f"Verifikasi Accuracy (sama dengan scikit-learn): {verify_info['accuracy']:.4f}")
    print(
        f"Macro Avg -> Precision: {verify_info['report']['macro avg']['precision']:.4f}, "
        f"Recall: {verify_info['report']['macro avg']['recall']:.4f}, "
        f"F1: {verify_info['report']['macro avg']['f1-score']:.4f}"
    )


if __name__ == "__main__":
    main()
