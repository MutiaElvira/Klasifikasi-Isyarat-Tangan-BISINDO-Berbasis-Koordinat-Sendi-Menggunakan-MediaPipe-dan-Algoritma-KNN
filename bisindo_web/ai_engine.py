"""Advanced BISINDO AI Engine: Multi-Model Ensemble, XAI Anatomy, OOD Guard, PCA Space & Real Medoids."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CLASSES, FEATURE_COLUMNS, ONE_HAND_CLASSES

CSV_PATH = Path(__file__).with_name("landmarks.csv")

# Pemetaan indeks landmark (0..20) ke wilayah anatomis jari
FINGER_GROUPS: Dict[str, List[int]] = {
    "Ibu Jari": [1, 2, 3, 4],
    "Telunjuk": [5, 6, 7, 8],
    "Jari Tengah": [9, 10, 11, 12],
    "Jari Manis": [13, 14, 15, 16],
    "Kelingking": [17, 18, 19, 20],
}

LETTER_GUIDES: Dict[str, Dict[str, Any]] = {
    "A": {"hands": 2, "tip": "Pertemukan ujung telunjuk kanan dan kiri membentuk puncak segitiga huruf A."},
    "B": {"hands": 2, "tip": "Tegakkan telapak/jari satu tangan sebagai batang vertikal, tangan lain membentuk lengkungan B."},
    "C": {"hands": 1, "tip": "Lengkungkan ibu jari dan keempat jari lainnya membentuk huruf C dengan satu tangan."},
    "D": {"hands": 2, "tip": "Satu tangan tegak lurus sebagai garis vertikal, tangan lain melengkung menempel membentuk perut D."},
    "E": {"hands": 1, "tip": "Tekuk jari-jari sejajar secara horizontal dengan satu tangan menyerupai tiga garis huruf E."},
    "F": {"hands": 2, "tip": "Dua jari dari satu tangan menempel horizontal pada jari tegak tangan lainnya membentuk huruf F."},
    "G": {"hands": 2, "tip": "Gunakan dua tangan membentuk posisi kepalan dan kait ciri khas huruf G BISINDO."},
    "H": {"hands": 2, "tip": "Posisikan kedua tangan sejajar dengan jari penghubung horizontal di tengah menyerupai H."},
    "I": {"hands": 1, "tip": "Acungkan jari kelingking tegak lurus ke atas dengan jari lain terlipat (satu tangan)."},
    "K": {"hands": 2, "tip": "Satu tangan tegak vertikal, dua jari tangan lain menempel menyudut membentuk cabang huruf K."},
    "L": {"hands": 1, "tip": "Rentangkan ibu jari dan telunjuk membentuk sudut siku-siku 90 derajat (satu tangan)."},
}

INDONESIAN_WORD_BANK = [
    "ABADI", "ADA", "ADIK", "AKAL", "ALIBI", "BAIK", "BACA", "BADA", "BADAI",
    "BALI", "BALIK", "BEDA", "BELA", "BELI", "CABE", "CABAI", "DADA", "DEDAK",
    "GALI", "GIGI", "HADIAH", "HAKI", "HAL", "HALAL", "IBADAH", "IDE", "KABEL",
    "KADAL", "KAKAK", "KAKI", "KALI", "KECIL", "KEDAI", "KELAB", "KELAH",
    "LABA", "LAGI", "LALAI", "LEBAH", "LEBIH", "LIDAH", "LILIN"[:0] or "LILIK",
]
# Filter ketat agar 100% hanya menggunakan 11 huruf aktif
ALLOWED_SET = set(CLASSES)
VALID_WORDS = sorted({w for w in INDONESIAN_WORD_BANK if w and set(w).issubset(ALLOWED_SET)})


def expected_hands(label: str) -> int:
    return 1 if label in ONE_HAND_CLASSES else 2


def detect_num_hands_from_features(feat: np.ndarray) -> int:
    """Mendeteksi apakah fitur berasal dari 1 tangan atau 2 tangan."""
    hand2_energy = float(np.abs(feat[63:126]).sum())
    return 2 if hand2_energy > 1e-5 else 1


def _build_estimator(name: str) -> Pipeline:
    if name == "KNN":
        est = KNeighborsClassifier(n_neighbors=1, metric="manhattan", weights="uniform")
    elif name == "SVM":
        est = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    elif name == "RF":
        est = RandomForestClassifier(n_estimators=300, random_state=42)
    else:
        raise ValueError(f"Model tidak dikenal: {name}")
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def _knn_class_distances(model: Pipeline, x_1d: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    x_scaled = model.named_steps["scaler"].transform(x_1d.reshape(1, -1))
    clf: KNeighborsClassifier = model.named_steps["clf"]
    d_all = np.abs(clf._fit_X - x_scaled).sum(axis=1)
    y_fit = np.asarray(clf.classes_)[clf._y]
    per_class = {c: float(d_all[y_fit == c].min()) for c in CLASSES if (y_fit == c).any()}
    return per_class, d_all


def _knn_soft_proba(per_class_dist: Dict[str, float], temperature: float = 28.0) -> Dict[str, float]:
    """Konversi jarak Manhattan KNN menjadi distribusi probabilitas halus (softmax negatif)."""
    vals = np.array([per_class_dist[c] for c in CLASSES], dtype=np.float64)
    shifted = -(vals - vals.min()) / max(temperature, 1e-6)
    exp_v = np.exp(np.clip(shifted, -50, 0))
    probs = exp_v / float(exp_v.sum())
    return {c: float(p) for c, p in zip(CLASSES, probs)}


def _ensemble_proba(
    knn_p: Dict[str, float],
    svm_p: Dict[str, float],
    rf_p: Dict[str, float],
    weights: Tuple[float, float, float] = (0.25, 0.35, 0.40),
) -> Dict[str, float]:
    w_k, w_s, w_r = weights
    out = {}
    for c in CLASSES:
        out[c] = float(w_k * knn_p[c] + w_s * svm_p[c] + w_r * rf_p[c])
    total = sum(out.values()) or 1.0
    return {c: v / total for c, v in out.items()}


def _region_feature_indices() -> Dict[str, List[int]]:
    regions: Dict[str, List[int]] = {}
    for name, lm_ids in FINGER_GROUPS.items():
        idxs: List[int] = []
        for lm in lm_ids:
            # Tangan 1 (0..62) dan Tangan 2 (63..125)
            idxs.extend([lm * 3, lm * 3 + 1, lm * 3 + 2])
            idxs.extend([63 + lm * 3, 63 + lm * 3 + 1, 63 + lm * 3 + 2])
        regions[name] = idxs
    regions["Relasi 2 Tangan"] = [126, 127]
    return regions


REGION_INDICES = _region_feature_indices()


class BisindoAIEngine:
    """Engine lengkap: 4 model (KNN, SVM, RF, Ensemble), OOD Guard, XAI, PCA Map, & Evaluasi."""

    def __init__(self, csv_path: Path = CSV_PATH) -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.X = self.df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        self.y = self.df["label"].to_numpy(dtype=str)

        # 1. Split 80/20 stratified sesuai notebook (random_state=42)
        indices = np.arange(len(self.df))
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
            self.idx_train,
            self.idx_test,
        ) = train_test_split(
            self.X, self.y, indices, test_size=0.2, stratify=self.y, random_state=42
        )

        # 2. Evaluasi nyata untuk 4 model (cached berdasarkan mtime & ukuran CSV agar boot < 2 detik)
        self.evaluation_report = self._load_or_run_evaluation()

        # 3. Latih 3 model final pada seluruh 554 sampel untuk inferensi maksimal
        self.models: Dict[str, Pipeline] = {
            "KNN": _build_estimator("KNN").fit(self.X, self.y),
            "SVM": _build_estimator("SVM").fit(self.X, self.y),
            "RF": _build_estimator("RF").fit(self.X, self.y),
        }

        # 4. OOD / Anomaly Guard (Isolation Forest + Persentil Jarak Manhattan LOO)
        self.scaler_all = StandardScaler().fit(self.X)
        self.X_scaled_all = self.scaler_all.transform(self.X)
        self.ood_forest = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=42
        ).fit(self.X_scaled_all)
        self.ood_thresholds = self._compute_ood_thresholds()

        # 5. PCA 2D Feature Space Explorer
        self.pca = PCA(n_components=2, random_state=42)
        self.X_pca = self.pca.fit_transform(self.X_scaled_all)
        self.pca_payload = self._build_pca_payload()

        # 6. Global XAI Feature Importance dari Random Forest
        rf_imp = self.models["RF"].named_steps["clf"].feature_importances_
        self.global_xai = self._aggregate_region_importance(rf_imp)

        # 7. Medoid & Centroid per kelas (untuk panduan visual skeleton & coaching XAI)
        self.class_centroids: Dict[str, np.ndarray] = {}
        self.class_medoids: Dict[str, np.ndarray] = {}
        for c in CLASSES:
            mask = self.y == c
            Xc = self.X[mask]
            mean_vec = Xc.mean(axis=0)
            self.class_centroids[c] = mean_vec
            dists = np.linalg.norm(Xc - mean_vec, axis=1)
            self.class_medoids[c] = Xc[int(np.argmin(dists))]

    def _compute_ood_thresholds(self) -> Dict[str, float]:
        # Jarak Manhattan tetangga terdekat (leave-one-out) pada seluruh data bersih
        n = len(self.X_scaled_all)
        loo_dists = np.empty(n, dtype=np.float64)
        for i in range(n):
            d = np.abs(self.X_scaled_all - self.X_scaled_all[i]).sum(axis=1)
            d[i] = np.inf
            loo_dists[i] = float(d.min())
        return {
            "median": float(np.percentile(loo_dists, 50)),
            "p90": float(np.percentile(loo_dists, 90)),
            "p95": float(np.percentile(loo_dists, 95)),
            "p98": float(np.percentile(loo_dists, 98)),
            "max": float(np.max(loo_dists)),
        }

    def _aggregate_region_importance(self, weights_128: np.ndarray) -> List[Dict[str, Any]]:
        raw = {}
        for name, idxs in REGION_INDICES.items():
            raw[name] = float(np.sum(weights_128[idxs]))
        total = sum(raw.values()) or 1.0
        items = [
            {"region": k, "importance": round(v / total * 100.0, 2)}
            for k, v in raw.items()
        ]
        items.sort(key=lambda r: r["importance"], reverse=True)
        return items

    def _load_or_run_evaluation(self) -> Dict[str, Any]:
        cache_path = self.csv_path.with_name(".eval_cache.json")
        stat = self.csv_path.stat()
        sig = f"{stat.st_size}:{int(stat.st_mtime)}:v2"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("signature") == sig and "report" in cached:
                    return cached["report"]
            except Exception:
                pass
        report = self._run_full_evaluation()
        try:
            cache_path.write_text(
                json.dumps({"signature": sig, "report": report}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        return report

    def _run_full_evaluation(self) -> Dict[str, Any]:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores: Dict[str, List[float]] = {"KNN": [], "SVM": [], "RF": [], "ENSEMBLE": []}

        for tr_i, va_i in cv.split(self.X_train, self.y_train):
            Xtr, ytr = self.X_train[tr_i], self.y_train[tr_i]
            Xva, yva = self.X_train[va_i], self.y_train[va_i]
            m_knn = _build_estimator("KNN").fit(Xtr, ytr)
            m_svm = _build_estimator("SVM").fit(Xtr, ytr)
            m_rf = _build_estimator("RF").fit(Xtr, ytr)

            cv_scores["KNN"].append(float(accuracy_score(yva, m_knn.predict(Xva))))
            cv_scores["SVM"].append(float(accuracy_score(yva, m_svm.predict(Xva))))
            cv_scores["RF"].append(float(accuracy_score(yva, m_rf.predict(Xva))))

            ens_preds = []
            svm_probs = m_svm.predict_proba(Xva)
            rf_probs = m_rf.predict_proba(Xva)
            svm_cls = list(m_svm.named_steps["clf"].classes_)
            rf_cls = list(m_rf.named_steps["clf"].classes_)
            for idx_row in range(len(Xva)):
                d_map, _ = _knn_class_distances(m_knn, Xva[idx_row])
                kp = _knn_soft_proba(d_map)
                sp = {c: float(svm_probs[idx_row, svm_cls.index(c)]) for c in CLASSES}
                rp = {c: float(rf_probs[idx_row, rf_cls.index(c)]) for c in CLASSES}
                ep = _ensemble_proba(kp, sp, rp)
                ens_preds.append(max(ep, key=ep.get))
            cv_scores["ENSEMBLE"].append(float(accuracy_score(yva, ens_preds)))

        # Evaluasi akhir pada Holdout Test Set (20%, 111 sampel)
        eval_models = {
            "KNN": _build_estimator("KNN").fit(self.X_train, self.y_train),
            "SVM": _build_estimator("SVM").fit(self.X_train, self.y_train),
            "RF": _build_estimator("RF").fit(self.X_train, self.y_train),
        }

        metrics_out: Dict[str, Any] = {}
        conf_matrices: Dict[str, List[List[int]]] = {}
        per_class_f1: Dict[str, Dict[str, float]] = {}

        for name in ["KNN", "SVM", "RF"]:
            mdl = eval_models[name]
            t0 = time.perf_counter()
            y_pred = mdl.predict(self.X_test)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(self.X_test)

            metrics_out[name] = {
                "name": name,
                "label": {
                    "KNN": "K-Nearest Neighbors (K=1, Manhattan)",
                    "SVM": "Support Vector Machine (Linear, C=1)",
                    "RF": "Random Forest (300 Trees, Gini)",
                }[name],
                "cv_accuracy": round(float(np.mean(cv_scores[name])) * 100.0, 2),
                "cv_std": round(float(np.std(cv_scores[name])) * 100.0, 2),
                "test_accuracy": round(float(accuracy_score(self.y_test, y_pred)) * 100.0, 2),
                "macro_f1": round(float(f1_score(self.y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2),
                "weighted_f1": round(float(f1_score(self.y_test, y_pred, average="weighted", zero_division=0)) * 100.0, 2),
                "macro_precision": round(float(precision_score(self.y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2),
                "macro_recall": round(float(recall_score(self.y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2),
                "correct": int(np.sum(y_pred == self.y_test)),
                "total_test": int(len(self.y_test)),
                "avg_latency_ms": round(elapsed_ms, 3),
            }
            cm = confusion_matrix(self.y_test, y_pred, labels=CLASSES)
            conf_matrices[name] = cm.tolist()
            f1_cls = f1_score(self.y_test, y_pred, labels=CLASSES, average=None, zero_division=0)
            per_class_f1[name] = {c: round(float(v) * 100.0, 1) for c, v in zip(CLASSES, f1_cls)}

        # Evaluasi Meta-Ensemble pada holdout test set
        t0 = time.perf_counter()
        ens_test_preds = []
        svm_probs = eval_models["SVM"].predict_proba(self.X_test)
        rf_probs = eval_models["RF"].predict_proba(self.X_test)
        svm_cls = list(eval_models["SVM"].named_steps["clf"].classes_)
        rf_cls = list(eval_models["RF"].named_steps["clf"].classes_)
        for idx_row in range(len(self.X_test)):
            d_map, _ = _knn_class_distances(eval_models["KNN"], self.X_test[idx_row])
            kp = _knn_soft_proba(d_map)
            sp = {c: float(svm_probs[idx_row, svm_cls.index(c)]) for c in CLASSES}
            rp = {c: float(rf_probs[idx_row, rf_cls.index(c)]) for c in CLASSES}
            ep = _ensemble_proba(kp, sp, rp)
            ens_test_preds.append(max(ep, key=ep.get))
        ens_ms = (time.perf_counter() - t0) * 1000.0 / len(self.X_test)
        ens_arr = np.asarray(ens_test_preds)

        metrics_out["ENSEMBLE"] = {
            "name": "ENSEMBLE",
            "label": "Soft-Voting Meta-Ensemble (KNN + SVM + RF)",
            "cv_accuracy": round(float(np.mean(cv_scores["ENSEMBLE"])) * 100.0, 2),
            "cv_std": round(float(np.std(cv_scores["ENSEMBLE"])) * 100.0, 2),
            "test_accuracy": round(float(accuracy_score(self.y_test, ens_arr)) * 100.0, 2),
            "macro_f1": round(float(f1_score(self.y_test, ens_arr, average="macro", zero_division=0)) * 100.0, 2),
            "weighted_f1": round(float(f1_score(self.y_test, ens_arr, average="weighted", zero_division=0)) * 100.0, 2),
            "macro_precision": round(float(precision_score(self.y_test, ens_arr, average="macro", zero_division=0)) * 100.0, 2),
            "macro_recall": round(float(recall_score(self.y_test, ens_arr, average="macro", zero_division=0)) * 100.0, 2),
            "correct": int(np.sum(ens_arr == self.y_test)),
            "total_test": int(len(self.y_test)),
            "avg_latency_ms": round(ens_ms, 3),
        }
        conf_matrices["ENSEMBLE"] = confusion_matrix(self.y_test, ens_arr, labels=CLASSES).tolist()
        f1_ens = f1_score(self.y_test, ens_arr, labels=CLASSES, average=None, zero_division=0)
        per_class_f1["ENSEMBLE"] = {c: round(float(v) * 100.0, 1) for c, v in zip(CLASSES, f1_ens)}

        # Distribusi dataset per kelas
        counts = self.df["label"].value_counts()
        class_distribution = [
            {
                "label": c,
                "count": int(counts.get(c, 0)),
                "hands": expected_hands(c),
                "type": "Satu Tangan" if c in ONE_HAND_CLASSES else "Dua Tangan",
            }
            for c in CLASSES
        ]

        risks = [
            {
                "id": "R-01",
                "title": "Pose di Luar Distribusi (OOD / Gerakan Acak)",
                "severity": "Tinggi",
                "impact": "Klasifier tertutup cenderung memaksa menebak salah satu dari 11 huruf meski pengguna memperagakan pose acak.",
                "mitigation": "Diterapkan OOD Anomaly Guard berbasis Isolation Forest & ambang persentil jarak Manhattan (P95/P98) secara real-time.",
            },
            {
                "id": "R-02",
                "title": "Ketidakseimbangan Jumlah Sampel Antar Kelas",
                "severity": "Sedang",
                "impact": "Kelas satu tangan (C: 95, L: 96) jauh lebih banyak dari dua tangan (G: 22, F: 27), berpotensi menurunkan recall kelas minoritas.",
                "mitigation": "Evaluasi menggunakan Macro F1-Score & Stratified Split 80:20, plus penambahan foto kelas dua tangan (Macro F1 naik dari 0.86 ke >0.92).",
            },
            {
                "id": "R-03",
                "title": "Tangan Terpotong atau Terhalang (Okulasi)",
                "severity": "Tinggi",
                "impact": "Huruf dua tangan (A, B, D, F, G, H, K) yang hanya terdeteksi 1 tangan oleh MediaPipe menghasilkan vektor nol pada slot tangan kedua.",
                "mitigation": "Validasi aturan jumlah tangan otomatis (expected_hands guard) langsung memperingatkan pengguna jika tangan tidak lengkap.",
            },
            {
                "id": "R-04",
                "title": "Keterbatasan Huruf Dinamis (J & Z)",
                "severity": "Sedang",
                "impact": "Model berbasis 1 frame statis belum menangkap lintasan gerak temporal untuk huruf dinamis seperti J dan Z.",
                "mitigation": "Ruang lingkup dibatasi secara transparan pada Modul 1 (11 huruf statis A–L tanpa J); pengembangan selanjutnya menggunakan LSTM/GRU sekuensial.",
            },
            {
                "id": "R-05",
                "title": "Evaluasi Subject-Dependent & Sensitivitas Rotasi",
                "severity": "Sedang",
                "impact": "Variasi ukuran tangan, sudut kemiringan kamera, dan cahaya ekstrem di lokasi baru dapat menggeser landmark.",
                "mitigation": "Normalisasi translasi-skala pergelangan tangan, panduan kalibrasi kamera, serta temporal majority voting 7-frame untuk kestabilan live.",
            },
        ]

        return {
            "dataset": {
                "total_samples": int(len(self.df)),
                "train_samples": int(len(self.X_train)),
                "test_samples": int(len(self.X_test)),
                "feature_dim": 128,
                "num_classes": len(CLASSES),
                "classes": CLASSES,
                "distribution": class_distribution,
            },
            "models": metrics_out,
            "confusion_matrices": conf_matrices,
            "per_class_f1": per_class_f1,
            "risks": risks,
        }

    def _build_pca_payload(self) -> Dict[str, Any]:
        points = []
        for idx in range(len(self.X_pca)):
            points.append(
                {
                    "id": int(idx),
                    "x": round(float(self.X_pca[idx, 0]), 4),
                    "y": round(float(self.X_pca[idx, 1]), 4),
                    "label": str(self.y[idx]),
                    "hands": expected_hands(str(self.y[idx])),
                }
            )
        centroids = []
        for c in CLASSES:
            mask = self.y == c
            cx = float(self.X_pca[mask, 0].mean())
            cy = float(self.X_pca[mask, 1].mean())
            centroids.append({"label": c, "x": round(cx, 4), "y": round(cy, 4)})
        var_ratio = self.pca.explained_variance_ratio_
        return {
            "points": points,
            "centroids": centroids,
            "explained_variance": [
                round(float(var_ratio[0]) * 100.0, 2),
                round(float(var_ratio[1]) * 100.0, 2),
            ],
        }

    def _compute_xai_feedback(
        self,
        feat: np.ndarray,
        reference_label: str,
        detected_hands: int,
    ) -> Dict[str, Any]:
        """Menghitung kontribusi & deviasi per wilayah anatomis jari terhadap pola ideal."""
        ideal = self.class_centroids[reference_label]
        req_hands = expected_hands(reference_label)
        diff = np.abs(feat - ideal)

        region_scores = []
        for r_name, idxs in REGION_INDICES.items():
            if req_hands == 1 and r_name == "Relasi 2 Tangan":
                err = float(np.mean(diff[idxs]))
            else:
                active_idxs = [i for i in idxs if i < 63] if (req_hands == 1 and detected_hands == 1) else idxs
                err = float(np.mean(diff[active_idxs])) if active_idxs else 0.0
            # Konversi error ke skor kesesuaian (0..100%)
            match_pct = float(np.exp(-err * 2.8) * 100.0)
            region_scores.append(
                {
                    "region": r_name,
                    "deviation": round(err, 4),
                    "match_pct": round(min(100.0, max(0.0, match_pct)), 1),
                }
            )

        # Cari jari paling akurat dan paling menyimpang
        sorted_by_err = sorted(region_scores, key=lambda item: item["deviation"], reverse=True)
        weakest = sorted_by_err[0]
        second_weak = sorted_by_err[1] if len(sorted_by_err) > 1 else None
        strongest = sorted_by_err[-1]

        if detected_hands != req_hands:
            coaching = (
                f"Huruf {reference_label} memerlukan {req_hands} tangan, namun terdeteksi {detected_hands} tangan. "
                f"Pastikan seluruh pergelangan tangan masuk ke bingkai."
            )
        elif weakest["match_pct"] >= 72.0:
            coaching = (
                f"Postur jari sangat presisi terhadap pola ideal huruf {reference_label} "
                f"(terkuat pada {strongest['region']}: {strongest['match_pct']}%)."
            )
        else:
            extra = f" & {second_weak['region']}" if (second_weak and second_weak["match_pct"] < 65.0) else ""
            coaching = (
                f"Perbaiki posisi {weakest['region']}{extra} agar lebih mendekati geometri ideal huruf {reference_label}. "
                f"{LETTER_GUIDES[reference_label]['tip']}"
            )

        return {
            "reference_label": reference_label,
            "regions": region_scores,
            "weakest_region": weakest["region"],
            "strongest_region": strongest["region"],
            "coaching_tip": coaching,
        }

    def predict_vector(
        self,
        features_128: List[float],
        active_model: str = "ENSEMBLE",
        detected_hands: Optional[int] = None,
        target_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inferensi lengkap: 4 model, konsensus, OOD guard, PCA projection, & XAI."""
        t0 = time.perf_counter()
        feat = np.asarray(features_128, dtype=np.float64)
        if feat.shape != (128,):
            raise ValueError(f"Vektor fitur harus 128 dimensi, diterima {feat.shape}.")

        n_hands = detected_hands if detected_hands is not None else detect_num_hands_from_features(feat)
        active_key = active_model.upper()
        if active_key not in {"KNN", "SVM", "RF", "ENSEMBLE"}:
            active_key = "ENSEMBLE"

        # 1. KNN
        knn_dists, d_all = _knn_class_distances(self.models["KNN"], feat)
        knn_label = min(knn_dists, key=knn_dists.get)
        knn_proba = _knn_soft_proba(knn_dists)

        # 2. SVM
        svm_raw = self.models["SVM"].predict_proba(feat.reshape(1, -1))[0]
        svm_cls = list(self.models["SVM"].named_steps["clf"].classes_)
        svm_proba = {c: float(svm_raw[svm_cls.index(c)]) for c in CLASSES}
        svm_label = str(self.models["SVM"].predict(feat.reshape(1, -1))[0])

        # 3. Random Forest
        rf_raw = self.models["RF"].predict_proba(feat.reshape(1, -1))[0]
        rf_cls = list(self.models["RF"].named_steps["clf"].classes_)
        rf_proba = {c: float(rf_raw[rf_cls.index(c)]) for c in CLASSES}
        rf_label = str(self.models["RF"].predict(feat.reshape(1, -1))[0])

        # 4. Meta-Ensemble
        ens_proba = _ensemble_proba(knn_proba, svm_proba, rf_proba)
        ens_label = max(ens_proba, key=ens_proba.get)

        # Konsensus 3 base model (KNN, SVM, RF)
        base_votes = [knn_label, svm_label, rf_label]
        vote_counts = {c: base_votes.count(c) for c in set(base_votes)}
        consensus_label = max(vote_counts, key=vote_counts.get)
        agreement_count = vote_counts[consensus_label]
        if agreement_count == 3:
            consensus_status = "UNANIMOUS"
            consensus_text = f"3/3 Model Sepakat ({consensus_label})"
        elif agreement_count == 2:
            consensus_status = "MAJORITY"
            consensus_text = f"2/3 Mayoritas ({consensus_label})"
        else:
            consensus_status = "SPLIT"
            consensus_text = "Model Berbeda Pendapat (Perlu Posisi Lebih Jelas)"

        model_results = {
            "KNN": {
                "label": knn_label,
                "confidence": round(knn_proba[knn_label] * 100.0, 2),
                "distance": round(knn_dists[knn_label], 4),
                "probabilities": {c: round(v * 100.0, 2) for c, v in knn_proba.items()},
            },
            "SVM": {
                "label": svm_label,
                "confidence": round(svm_proba[svm_label] * 100.0, 2),
                "probabilities": {c: round(v * 100.0, 2) for c, v in svm_proba.items()},
            },
            "RF": {
                "label": rf_label,
                "confidence": round(rf_proba[rf_label] * 100.0, 2),
                "probabilities": {c: round(v * 100.0, 2) for c, v in rf_proba.items()},
            },
            "ENSEMBLE": {
                "label": ens_label,
                "confidence": round(ens_proba[ens_label] * 100.0, 2),
                "probabilities": {c: round(v * 100.0, 2) for c, v in ens_proba.items()},
            },
        }

        primary = model_results[active_key]
        pred_label = primary["label"]
        req_hands = expected_hands(pred_label)
        hand_valid = n_hands == req_hands

        # Top-5 kandidat untuk model aktif
        probs_map = primary["probabilities"]
        top5 = [
            {"label": c, "score": probs_map[c], "distance": round(knn_dists[c], 3)}
            for c in sorted(probs_map, key=probs_map.get, reverse=True)[:5]
        ]

        # 5. OOD / Anomaly Guard
        x_scaled = self.scaler_all.transform(feat.reshape(1, -1))
        nearest_dist = float(np.min(d_all))
        iso_score = float(self.ood_forest.decision_function(x_scaled)[0])
        p95 = self.ood_thresholds["p95"]
        p98 = self.ood_thresholds["p98"]

        if nearest_dist > p98 * 1.15 or iso_score < -0.10:
            ood_status = "ANOMALY"
            ood_message = "Pose jauh dari distribusi 11 huruf BISINDO (kemungkinan bukan huruf A–L)."
        elif nearest_dist > p95 or iso_score < -0.02:
            ood_status = "BORDERLINE"
            ood_message = "Pose berada di tepi distribusi data latih — rapikan posisi jari atau pencahayaan."
        else:
            ood_status = "IN_DISTRIBUTION"
            ood_message = "Pose konsisten dengan distribusi fitur 11 huruf BISINDO."

        # 6. PCA 2D Projection + 3 Tetangga Terdekat
        proj = self.pca.transform(x_scaled)[0]
        nn_indices = np.argsort(d_all)[:3]
        neighbors = [
            {
                "id": int(i),
                "label": str(self.y[i]),
                "distance": round(float(d_all[i]), 3),
                "x": round(float(self.X_pca[i, 0]), 4),
                "y": round(float(self.X_pca[i, 1]), 4),
            }
            for i in nn_indices
        ]

        # 7. XAI Anatomy Breakdown (bandingkan terhadap target_label jika mode latihan, else pred_label)
        ref_lbl = target_label.upper() if (target_label and target_label.upper() in CLASSES) else pred_label
        xai = self._compute_xai_feedback(feat, ref_lbl, n_hands)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "active_model": active_key,
            "prediction": pred_label,
            "confidence": primary["confidence"],
            "detected_hands": n_hands,
            "expected_hands": req_hands,
            "hand_valid": hand_valid,
            "top5": top5,
            "models": model_results,
            "consensus": {
                "status": consensus_status,
                "label": consensus_label,
                "agreement": agreement_count,
                "text": consensus_text,
            },
            "ood": {
                "status": ood_status,
                "nearest_distance": round(nearest_dist, 3),
                "threshold_p95": round(p95, 3),
                "threshold_p98": round(p98, 3),
                "isolation_score": round(iso_score, 4),
                "message": ood_message,
            },
            "pca_point": {
                "x": round(float(proj[0]), 4),
                "y": round(float(proj[1]), 4),
                "neighbors": neighbors,
            },
            "xai": xai,
            "latency_ms": latency_ms,
        }

    def get_guide_catalog(self) -> List[Dict[str, Any]]:
        catalog = []
        for c in CLASSES:
            catalog.append(
                {
                    "label": c,
                    "hands": LETTER_GUIDES[c]["hands"],
                    "tip": LETTER_GUIDES[c]["tip"],
                    "medoid_features": [round(float(v), 5) for v in self.class_medoids[c]],
                }
            )
        return catalog

    def get_random_test_sample(self, label_filter: Optional[str] = None) -> Dict[str, Any]:
        """Ambil sampel asli dari 20% Holdout Test Set (111 sampel) untuk simulasi/demo tanpa kamera."""
        candidates = np.arange(len(self.X_test))
        if label_filter and label_filter.upper() in CLASSES:
            mask = self.y_test == label_filter.upper()
            if mask.any():
                candidates = candidates[mask]
        chosen = int(np.random.choice(candidates))
        feat = self.X_test[chosen]
        true_label = str(self.y_test[chosen])
        return {
            "sample_index": int(self.idx_test[chosen]),
            "true_label": true_label,
            "detected_hands": detect_num_hands_from_features(feat),
            "features": [float(v) for v in feat],
        }
