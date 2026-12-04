"""Skrip pelatihan dan evaluasi model KNN untuk klasifikasi isyarat BISINDO."""

import argparse
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import CLASSES, FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Latih dan evaluasi model KNN dari landmarks.csv."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="landmarks.csv",
        help="Berkas CSV fitur landmark (default: landmarks.csv).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="knn_bisindo.joblib",
        help="Berkas keluaran model joblib (default: knn_bisindo.joblib).",
    )
    parser.add_argument(
        "--cm-csv",
        type=str,
        default="confusion_matrix.csv",
        help="Berkas keluaran confusion matrix CSV (default: confusion_matrix.csv).",
    )
    parser.add_argument(
        "--cm-png",
        type=str,
        default="confusion_matrix.png",
        help="Berkas keluaran gambar confusion matrix PNG (default: confusion_matrix.png).",
    )
    return parser.parse_args()


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list,
    csv_path: Path,
    png_path: Path,
) -> None:
    """Menyimpan confusion matrix ke format CSV dan gambar PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(csv_path, index=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Confusion Matrix Klasifikasi BISINDO (KNN)")
    ax.set_xlabel("Label Prediksi")
    ax.set_ylabel("Label Sebenarnya")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    input_csv: Path,
    model_path: Path,
    cm_csv_path: Path,
    cm_png_path: Path,
) -> dict:
    """Menjalankan pipeline split, GridSearchCV, evaluasi, dan penyimpanan model."""
    df = pd.read_csv(input_csv)
    if df.empty:
        raise ValueError(f"Berkas {input_csv} kosong.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()

    # Bagi data 80/20 secara stratified agar proporsi kelas tetap seimbang
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]
    )

    param_grid = {
        "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    # Pencarian hyperparameter hanya dilakukan pada data latih
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_params = grid.best_params_
    cv_accuracy = float(grid.best_score_)

    y_pred = grid.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))

    present_labels = [c for c in CLASSES if c in set(y)]
    if not present_labels:
        present_labels = sorted(set(y))

    report = classification_report(
        y_test, y_pred, labels=present_labels, digits=4, zero_division=0
    )

    print("=== Hasil GridSearchCV (Data Latih) ===")
    print(f"Parameter terbaik : {best_params}")
    print(f"Akurasi CV (5-fold): {cv_accuracy:.4f}")
    print("\n=== Evaluasi Data Uji (20%) ===")
    print(f"Akurasi uji       : {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    save_confusion_matrix(y_test, y_pred, present_labels, cm_csv_path, cm_png_path)
    print(f"Confusion matrix disimpan ke: {cm_csv_path} dan {cm_png_path}")

    # Latih ulang model terbaik pada seluruh data sebelum disimpan
    final_model = clone(grid.best_estimator_)
    final_model.fit(X, y)
    joblib.dump(final_model, model_path)
    print(f"Model akhir (dilatih pada seluruh {len(df)} sampel) disimpan ke: {model_path}")

    return {
        "best_params": best_params,
        "cv_accuracy": cv_accuracy,
        "test_accuracy": test_accuracy,
        "report": report,
    }


def main() -> None:
    args = parse_args()
    train_and_evaluate(
        input_csv=Path(args.input),
        model_path=Path(args.model),
        cm_csv_path=Path(args.cm_csv),
        cm_png_path=Path(args.cm_png),
    )


if __name__ == "__main__":
    main()
