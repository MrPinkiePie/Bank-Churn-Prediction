"""Evaluación de modelos, curvas diagnósticas e interpretabilidad con SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR


def evaluate_model(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evalúa un pipeline entrenado sobre el conjunto de prueba."""
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    strategy_name: str,
    output_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> None:
    """Guarda la matriz de confusión del modelo ganador."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Fuga (0)", "Fuga (1)"],
        yticklabels=["No Fuga (0)", "Fuga (1)"],
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusión — Modelo Ganador ({strategy_name})", fontweight="bold")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor Real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_comparison(
    y_test: pd.Series,
    probas_by_strategy: dict[str, np.ndarray],
    output_path: Path = FIGURES_DIR / "roc_pr_curves.png",
) -> None:
    """Grafica curvas ROC y Precision-Recall comparando todas las estrategias."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Curva ROC
    for name, y_proba in probas_by_strategy.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Curva ROC por Estrategia", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(linestyle="--", alpha=0.4)

    # Curva Precision-Recall
    baseline = float(np.mean(y_test))
    for name, y_proba in probas_by_strategy.items():
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap_val = average_precision_score(y_test, y_proba)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP = {ap_val:.3f})")
    axes[1].axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.2f})")
    axes[1].set_title("Curva Precision-Recall por Estrategia", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance_gain(
    xgb_model: Any,
    feature_names: list[str],
    output_path: Path = FIGURES_DIR / "feature_importance_gain.png",
) -> None:
    """Grafica la importancia de características por ganancia (Gain) de XGBoost."""
    booster = xgb_model.get_booster()
    score_dict = booster.get_score(importance_type="gain")

    # Mapear f0, f1... a los nombres reales si fuera necesario
    mapped_scores: dict[str, float] = {}
    for k, v in score_dict.items():
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            col_name = feature_names[idx] if idx < len(feature_names) else k
        else:
            col_name = k
        mapped_scores[col_name] = v

    imp_df = (
        pd.DataFrame(
            {"feature": list(mapped_scores.keys()), "gain": list(mapped_scores.values())}
        )
        .sort_values("gain", ascending=True)
        .tail(15)
    )

    fig, ax = plt.subplots(figsize=(9, max(4.5, len(imp_df) * 0.42)))
    ax.barh(imp_df["feature"], imp_df["gain"], color="#2980b9", edgecolor="#1c2833")
    ax.set_title("Importancia de Características por Ganancia (XGBoost)", fontweight="bold")
    ax.set_xlabel("Ganancia promedio (Gain)")
    ax.set_ylabel("Característica")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(
    xgb_model: Any,
    X_test: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "shap_summary.png",
) -> None:
    """Genera y guarda el gráfico SHAP summary plot para interpretabilidad del modelo."""
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("Interpretabilidad SHAP — Impacto de Variables en la Fuga", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
