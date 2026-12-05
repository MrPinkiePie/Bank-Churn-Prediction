"""Preprocesamiento e ingeniería de características para Bank Churn Prediction.

Mantiene todas las transformaciones del flujo original (eliminación de customer_id y
codificación one-hot de gender) y las extiende incorporando la codificación de country
y variables derivadas del dominio bancario para enriquecer la selección con Boruta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL, TARGET_COL


def build_features(df: pd.DataFrame, include_engineered: bool = True) -> pd.DataFrame:
    """Aplica limpieza, transformaciones originales y feature engineering bancario.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame crudo con las columnas originales del dataset bancario.
    include_engineered : bool, default=True
        Si es True, agrega variables derivadas de negocio (ratios financieros y
        perfiles de vinculación).

    Returns
    -------
    pd.DataFrame
        DataFrame transformado listo para partición, selección con Boruta y modelado.
    """
    data = df.copy()

    # 1. Transformación original: eliminar identificador único del cliente
    if ID_COL in data.columns:
        data = data.drop(columns=[ID_COL])

    # 2. Ingeniería de características de dominio bancario (antes del one-hot encoding)
    if include_engineered:
        # Indicador de saldo cero (~36% de la cartera tiene balance = 0)
        data["is_zero_balance"] = (data["balance"] == 0).astype(int)

        # Ratio saldo / salario estimado (evitando división por cero)
        data["balance_to_salary_ratio"] = data["balance"] / (data["estimated_salary"] + 1.0)

        # Proporción de vida del cliente vinculada al banco
        data["tenure_by_age"] = data["tenure"] / np.maximum(data["age"], 1)

        # Puntaje crediticio relativo a la edad
        data["credit_score_by_age"] = data["credit_score"] / np.maximum(data["age"], 1)

        # Saldo promedio por producto contratado
        data["balance_per_product"] = data["balance"] / np.maximum(data["products_number"], 1)

        # Tasa de adquisición de productos por año de antigüedad
        data["products_per_tenure"] = data["products_number"] / (data["tenure"] + 1.0)

        # Interacción de compromiso: cliente activo con tarjeta de crédito
        data["active_with_card"] = (
            (data["active_member"] == 1) & (data["credit_card"] == 1)
        ).astype(int)

        # Indicador de cliente con múltiples productos (>= 3 muestra alta fuga en EDA)
        data["high_products_flag"] = (data["products_number"] >= 3).astype(int)

    # 3. Transformación original + extensión: One-Hot Encoding para gender y country
    cat_cols = [col for col in ["gender", "country"] if col in data.columns]
    if cat_cols:
        data = pd.get_dummies(data, columns=cat_cols, dtype=int)

    # Garantizar tipos numéricos puros (evitar columnas bool para Boruta/SHAP)
    for col in data.columns:
        if data[col].dtype == bool:
            data[col] = data[col].astype(int)

    return data


def split_features_target(
    df: pd.DataFrame, target_col: str = TARGET_COL
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa matriz de características X y variable objetivo y."""
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en el DataFrame.")
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y
