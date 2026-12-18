"""FastAPI Inference & Analytics Server untuk BISINDO Vision AI Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_engine import BisindoAIEngine, LETTER_GUIDES, VALID_WORDS
from features import CLASSES, ONE_HAND_CLASSES

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

TEAM_INFO = {
    "title": "BISINDO Vision AI Studio",
    "subtitle": "Sistem Klasifikasi & Pembelajaran Isyarat Tangan BISINDO Berbasis 128-Dim Geometric Keypoints & Meta-Ensemble AI",
    "course": "UAS Kecerdasan Buatan — 2026",
    "institution": "Teknik Informatika • Fakultas Sains & Teknologi • UIN Sultan Syarif Kasim Riau",
    "members": [
        "Anggun Cahaya Adinda",
        "Asyajj Abdul Qais",
        "M. Zacky Pratama",
        "Mutia Putri Elvira",
        "Nazhiva Syauqi Ayera",
    ],
}

state: Dict[str, Any] = {"engine": None, "started_at": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t0 = time.perf_counter()
    state["engine"] = BisindoAIEngine()
    state["started_at"] = time.time()
    state["boot_seconds"] = round(time.perf_counter() - t0, 2)
    yield


app = FastAPI(
    title="BISINDO Vision AI — Inference & XAI API",
    description=(
        "REST API Inferensi Real-Time untuk Klasifikasi 11 Huruf Statis BISINDO (A–L tanpa J) "
        "dengan 4 Model (KNN, SVM, Random Forest, Meta-Ensemble), OOD Anomaly Guard, "
        "Explainable AI (XAI) Anatomi Jari, dan Proyeksi PCA 2D."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> BisindoAIEngine:
    eng = state.get("engine")
    if eng is None:
        raise HTTPException(status_code=503, detail="AI Engine sedang inisialisasi.")
    return eng


class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_length=128, max_length=128, description="Vektor 128 fitur landmark tangan ternormalisasi.")
    active_model: str = Field(default="ENSEMBLE", description="Model utama: ENSEMBLE, KNN, SVM, atau RF.")
    detected_hands: Optional[int] = Field(default=None, ge=0, le=2, description="Jumlah tangan terdeteksi MediaPipe.")
    target_label: Optional[str] = Field(default=None, description="Huruf target saat mode Latihan/Kuis untuk coaching XAI.")


class BatchItem(BaseModel):
    filename: str
    features: List[float] = Field(..., min_length=128, max_length=128)
    detected_hands: Optional[int] = Field(default=None, ge=0, le=2)
    expected_label: Optional[str] = Field(default=None)


class BatchPredictRequest(BaseModel):
    items: List[BatchItem] = Field(..., min_length=1, max_length=100)
    active_model: str = Field(default="ENSEMBLE")


@app.get("/api/health", tags=["System"])
def health() -> Dict[str, Any]:
    eng = _get_engine()
    return {
        "status": "online",
        "boot_seconds": state.get("boot_seconds", 0.0),
        "samples": len(eng.df),
        "classes": CLASSES,
        "models": ["ENSEMBLE", "RF", "SVM", "KNN"],
    }


@app.get("/api/bootstrap", tags=["Analytics"])
def bootstrap() -> Dict[str, Any]:
    """Mengembalikan seluruh data awal dashboard (evaluasi, PCA 2D, panduan skeleton, XAI global, kamus kata)."""
    eng = _get_engine()
    return {
        "team": TEAM_INFO,
        "classes": CLASSES,
        "one_hand_classes": sorted(ONE_HAND_CLASSES),
        "evaluation": eng.evaluation_report,
        "pca": eng.pca_payload,
        "global_xai": eng.global_xai,
        "guides": eng.get_guide_catalog(),
        "word_bank": VALID_WORDS,
        "ood_thresholds": eng.ood_thresholds,
    }


@app.post("/api/predict", tags=["Inference"])
def predict(req: PredictRequest) -> Dict[str, Any]:
    """Menjalankan inferensi 4 model sekaligus + Konsensus + OOD Guard + XAI Jari + Proyeksi PCA 2D."""
    eng = _get_engine()
    try:
        return eng.predict_vector(
            features_128=req.features,
            active_model=req.active_model,
            detected_hands=req.detected_hands,
            target_label=req.target_label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/predict-batch", tags=["Inference"])
def predict_batch(req: BatchPredictRequest) -> Dict[str, Any]:
    """Klasifikasi massal banyak sampel sekaligus untuk evaluasi cepat / guru SLB."""
    eng = _get_engine()
    results = []
    valid_hand_count = 0
    unanimous_count = 0
    ood_count = 0
    correct_count = 0
    labeled_count = 0

    for item in req.items:
        pred = eng.predict_vector(
            features_128=item.features,
            active_model=req.active_model,
            detected_hands=item.detected_hands,
            target_label=item.expected_label,
        )
        if pred["hand_valid"]:
            valid_hand_count += 1
        if pred["consensus"]["status"] == "UNANIMOUS":
            unanimous_count += 1
        if pred["ood"]["status"] == "ANOMALY":
            ood_count += 1
        is_match = None
        if item.expected_label and item.expected_label.upper() in CLASSES:
            labeled_count += 1
            is_match = pred["prediction"] == item.expected_label.upper()
            if is_match:
                correct_count += 1

        results.append(
            {
                "filename": item.filename,
                "prediction": pred["prediction"],
                "confidence": pred["confidence"],
                "detected_hands": pred["detected_hands"],
                "expected_hands": pred["expected_hands"],
                "hand_valid": pred["hand_valid"],
                "consensus": pred["consensus"]["text"],
                "consensus_status": pred["consensus"]["status"],
                "ood_status": pred["ood"]["status"],
                "knn": pred["models"]["KNN"]["label"],
                "svm": pred["models"]["SVM"]["label"],
                "rf": pred["models"]["RF"]["label"],
                "ensemble": pred["models"]["ENSEMBLE"]["label"],
                "expected_label": item.expected_label.upper() if item.expected_label else None,
                "is_match": is_match,
                "latency_ms": pred["latency_ms"],
            }
        )

    return {
        "summary": {
            "total": len(results),
            "valid_hands": valid_hand_count,
            "unanimous": unanimous_count,
            "anomalies": ood_count,
            "labeled_total": labeled_count,
            "labeled_correct": correct_count,
            "batch_accuracy": round(correct_count / labeled_count * 100.0, 2) if labeled_count else None,
        },
        "results": results,
    }


@app.get("/api/test-sample", tags=["Demo Simulator"])
def test_sample(
    label: Optional[str] = None,
    active_model: str = "ENSEMBLE",
    target_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Mengambil sampel nyata dari 20% Holdout Test Set (111 sampel) + hasil inferensi langsung."""
    eng = _get_engine()
    sample = eng.get_random_test_sample(label_filter=label)
    pred = eng.predict_vector(
        features_128=sample["features"],
        active_model=active_model,
        detected_hands=sample["detected_hands"],
        target_label=target_label,
    )
    return {
        "sample": sample,
        "result": pred,
    }


@app.get("/api/guides", tags=["Academy"])
def guides() -> Dict[str, Any]:
    eng = _get_engine()
    return {"guides": eng.get_guide_catalog(), "metadata": LETTER_GUIDES}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
