"""Servicio REST de inferencia para Bank Churn Prediction (FastAPI).

Expone endpoints de salud y predicción individual/lote reutilizando exactamente
el mismo pipeline de transformación (`src/features.py`) y las características
confirmadas por Boruta (`models/selected_features.json`).
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR
from src.features import build_features
from src.utils import load_model, setup_logger

logger = setup_logger("api")

MODEL_PATH = MODELS_DIR / "best_model_xgb.joblib"
FEATURES_PATH = MODELS_DIR / "selected_features.json"

_state: dict = {"model": None, "selected_features": []}


class CustomerInput(BaseModel):
    """Esquema de entrada de un cliente bancario (columnas crudas)."""

    credit_score: int = Field(..., ge=300, le=900, examples=[650])
    country: Literal["France", "Germany", "Spain"] = Field(..., examples=["Germany"])
    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    age: int = Field(..., ge=18, le=100, examples=[45])
    tenure: int = Field(..., ge=0, le=50, examples=[3])
    balance: float = Field(..., ge=0.0, examples=[125000.0])
    products_number: int = Field(..., ge=1, le=10, examples=[1])
    credit_card: int = Field(..., ge=0, le=1, examples=[1])
    active_member: int = Field(..., ge=0, le=1, examples=[0])
    estimated_salary: float = Field(..., ge=0.0, examples=[85000.0])


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerInput] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_tier: Literal["Bajo", "Medio", "Alto"]


class BatchPredictionResponse(BaseModel):
    total: int
    predictions: list[PredictionResponse]


def _load_artifacts(
    model_path: Path = MODEL_PATH, features_path: Path = FEATURES_PATH
) -> None:
    if not model_path.exists() or not features_path.exists():
        logger.warning(
            "Artefactos de modelo no encontrados en %s. Ejecuta 'python -m src.entrenar'.",
            MODELS_DIR,
        )
        return
    _state["model"] = load_model(model_path)
    with open(features_path, "r", encoding="utf-8") as f:
        _state["selected_features"] = json.load(f)["selected_features"]
    logger.info(
        "Modelo cargado (%d features seleccionadas por Boruta).",
        len(_state["selected_features"]),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="Bank Churn Prediction API",
    description="API de inferencia MLOps para predicción de fuga bancaria (Boruta + Optuna + XGBoost).",
    version="2.0.0",
    lifespan=lifespan,
)


def _prepare_inference_dataframe(records: list[dict], selected_features: list[str]) -> pd.DataFrame:
    """Aplica build_features y alinea columnas al orden exacto esperado por el modelo."""
    raw_df = pd.DataFrame(records)
    featured_df = build_features(raw_df, include_engineered=True)
    # Reindex rellena con 0 categorías one-hot ausentes en el payload individual
    return featured_df.reindex(columns=selected_features, fill_value=0)


def _classify_risk(prob: float) -> Literal["Bajo", "Medio", "Alto"]:
    if prob >= 0.70:
        return "Alto"
    if prob >= 0.40:
        return "Medio"
    return "Bajo"


@app.get("/health")
def health_check() -> dict:
    """Verifica el estado del servicio y la disponibilidad del modelo."""
    loaded = _state["model"] is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "n_features": len(_state["selected_features"]),
        "version": app.version,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerInput) -> PredictionResponse:
    """Predice la probabilidad de fuga para un único cliente."""
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    X_inf = _prepare_inference_dataframe([customer.model_dump()], _state["selected_features"])
    prob = float(_state["model"].predict_proba(X_inf)[0, 1])
    pred = int(prob >= 0.5)
    return PredictionResponse(
        churn_prediction=pred,
        churn_probability=round(prob, 4),
        risk_tier=_classify_risk(prob),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predice la probabilidad de fuga para un lote de clientes."""
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    records = [c.model_dump() for c in payload.customers]
    X_inf = _prepare_inference_dataframe(records, _state["selected_features"])
    probs = _state["model"].predict_proba(X_inf)[:, 1]
    preds = [
        PredictionResponse(
            churn_prediction=int(p >= 0.5),
            churn_probability=round(float(p), 4),
            risk_tier=_classify_risk(float(p)),
        )
        for p in probs
    ]
    return BatchPredictionResponse(total=len(preds), predictions=preds)
