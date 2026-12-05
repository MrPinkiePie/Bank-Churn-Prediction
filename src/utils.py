"""Utilidades generales para carga de datos, logging, persistencia y métricas."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_FILE,
    REPORTS_DIR,
)


def setup_logger(name: str = "bank_churn") -> logging.Logger:
    """Configura un logger estándar con formato legible."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def ensure_directories() -> None:
    """Asegura que todas las carpetas de salida existan."""
    for path in (
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def load_raw_data(filepath: Path | str = RAW_DATA_FILE) -> pd.DataFrame:
    """Carga el dataset crudo de fuga bancaria."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos en: {path}. "
            "Coloca 'Bank Customer Churn Prediction.csv' en data/raw/."
        )
    return pd.read_csv(path)


def save_json(data: dict[str, Any] | list[Any], filepath: Path | str) -> None:
    """Guarda un diccionario o lista en formato JSON con indentación."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_model(model: Any, filepath: Path | str) -> None:
    """Serializa un modelo o pipeline con joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(filepath: Path | str) -> Any:
    """Carga un modelo o pipeline serializado con joblib."""
    return joblib.load(filepath)
