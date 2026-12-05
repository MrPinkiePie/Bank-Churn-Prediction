"""Selección de características mediante el algoritmo Boruta."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier

from src.config import BORUTA_CONFIG, FIGURES_DIR, REPORTS_DIR


def run_boruta_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any] | None = None,
    save_artifacts: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """Ejecuta BorutaPy sobre el conjunto de entrenamiento para seleccionar variables relevantes.

    Boruta compara la importancia de cada variable real contra versiones permutadas
    (shadow features) de forma iterativa, evitando seleccionar ruido estadístico.

    Parameters
    ----------
    X_train : pd.DataFrame
        Matriz de entrenamiento (sin fuga de datos del conjunto de test).
    y_train : pd.Series
        Variable objetivo de entrenamiento.
    config : dict, optional
        Hiperparámetros de Boruta. Si es None, usa BORUTA_CONFIG.
    save_artifacts : bool, default=True
        Si es True, guarda el ranking en CSV y el gráfico en reports/figures/.

    Returns
    -------
    selected_features : list[str]
        Lista de variables seleccionadas (confirmadas y opcionalmente tentativas).
    ranking_df : pd.DataFrame
        Tabla completa con ranking, decisión e importancia de cada variable.
    """
    cfg = {**BORUTA_CONFIG, **(config or {})}

    rf = RandomForestClassifier(
        n_jobs=-1,
        class_weight="balanced",
        max_depth=cfg["rf_max_depth"],
        random_state=cfg["random_state"],
    )

    boruta_selector = BorutaPy(
        estimator=rf,
        n_estimators=cfg["n_estimators"],
        max_iter=cfg["max_iter"],
        alpha=cfg["alpha"],
        perc=cfg["perc"],
        random_state=cfg["random_state"],
        verbose=0,
    )

    boruta_selector.fit(X_train.to_numpy(), y_train.to_numpy())

    # Ajustar un Random Forest de referencia para reportar importancias interpretables
    rf_ref = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        class_weight="balanced",
        max_depth=cfg["rf_max_depth"],
        random_state=cfg["random_state"],
    )
    rf_ref.fit(X_train, y_train)

    decisions = []
    for confirmed, tentative in zip(boruta_selector.support_, boruta_selector.support_weak_):
        if confirmed:
            decisions.append("Confirmed")
        elif tentative:
            decisions.append("Tentative")
        else:
            decisions.append("Rejected")

    ranking_df = pd.DataFrame(
        {
            "feature": X_train.columns,
            "decision": decisions,
            "boruta_rank": boruta_selector.ranking_,
            "rf_importance": rf_ref.feature_importances_,
        }
    ).sort_values(by=["boruta_rank", "rf_importance"], ascending=[True, False]).reset_index(drop=True)

    if cfg.get("include_tentative", True):
        mask = ranking_df["decision"].isin(["Confirmed", "Tentative"])
    else:
        mask = ranking_df["decision"] == "Confirmed"

    selected_features = ranking_df.loc[mask, "feature"].tolist()

    # Salvaguarda por si Boruta fuera demasiado estricto
    if not selected_features:
        selected_features = ranking_df.head(5)["feature"].tolist()

    if save_artifacts:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        ranking_df.to_csv(REPORTS_DIR / "boruta_ranking.csv", index=False)
        _plot_boruta_results(ranking_df, FIGURES_DIR / "boruta_feature_selection.png")

    return selected_features, ranking_df


def _plot_boruta_results(ranking_df: pd.DataFrame, output_path: Path) -> None:
    """Genera un gráfico horizontal con las decisiones e importancias de Boruta."""
    palette = {
        "Confirmed": "#2ecc71",
        "Tentative": "#f39c12",
        "Rejected": "#e74c3c",
    }
    plot_df = ranking_df.sort_values("rf_importance", ascending=True)
    colors = [palette[d] for d in plot_df["decision"]]

    fig, ax = plt.subplots(figsize=(10, max(5, len(plot_df) * 0.42)))
    ax.barh(plot_df["feature"], plot_df["rf_importance"], color=colors, edgecolor="#2c3e50", alpha=0.9)
    ax.set_title("Selección de Características con Boruta (Importancia RF + Decisión)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importancia media de Gini (Random Forest)")
    ax.set_ylabel("Característica")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Leyenda manual
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=label)
        for label, color in palette.items()
    ]
    ax.legend(handles=handles, title="Decisión Boruta", loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
