"""Optimización bayesiana de hiperparámetros con Optuna y pipelines sin fuga de datos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, OPTUNA_CONFIG, RANDOM_STATE

optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_resampler(strategy: str, random_state: int = RANDOM_STATE):
    """Devuelve el objeto de balanceo de clases según la estrategia solicitada."""
    strategy = strategy.lower()
    if strategy == "undersampling":
        return RandomUnderSampler(random_state=random_state)
    if strategy == "oversampling":
        return RandomOverSampler(random_state=random_state)
    if strategy == "smote":
        return SMOTE(random_state=random_state)
    if strategy == "none":
        return None
    raise ValueError(
        f"Estrategia de balanceo desconocida: '{strategy}'. "
        "Usa 'undersampling', 'oversampling', 'smote' o 'none'."
    )


def build_xgb_pipeline(
    params: dict[str, Any],
    strategy: str = "undersampling",
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """Construye un pipeline imblearn (resampling + XGBClassifier) libre de data leakage."""
    model = XGBClassifier(
        **params,
        random_state=random_state,
        eval_metric="logloss",
        n_jobs=-1,
    )
    resampler = get_resampler(strategy, random_state=random_state)
    steps = []
    if resampler is not None:
        steps.append(("resampler", resampler))
    steps.append(("classifier", model))
    return ImbPipeline(steps=steps)


def _compute_cv_score(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, metric: str
) -> float:
    """Calcula la métrica objetivo de Optuna en cada fold."""
    if metric == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, zero_division=0))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, y_proba))
    if metric == "pr_auc":
        return float(average_precision_score(y_true, y_proba))
    raise ValueError(f"Métrica no soportada: {metric}")


def optimize_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str = "undersampling",
    n_trials: int | None = None,
    scoring_metric: str | None = None,
    cv_folds: int | None = None,
    random_state: int = RANDOM_STATE,
    save_plot: bool = True,
) -> tuple[dict[str, Any], float, optuna.Study]:
    """Optimiza los hiperparámetros de XGBoost usando Optuna (TPE) y StratifiedKFold.

    El balanceo de clases se aplica estrictamente dentro de cada fold de entrenamiento
    mediante `imblearn.pipeline.Pipeline` para evitar cualquier fuga de datos.

    Returns
    -------
    best_params : dict
        Mejores hiperparámetros encontrados para XGBClassifier.
    best_score : float
        Mejor puntuación promedio de validación cruzada.
    study : optuna.Study
        Objeto del estudio de Optuna para inspección adicional.
    """
    n_trials = n_trials or OPTUNA_CONFIG["n_trials"]
    scoring_metric = scoring_metric or OPTUNA_CONFIG["scoring_metric"]
    cv_folds = cv_folds or OPTUNA_CONFIG["cv_folds"]

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    X_np = X_train.to_numpy()
    y_np = y_train.to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }

        fold_scores = []
        for train_idx, val_idx in skf.split(X_np, y_np):
            X_tr, X_val = X_np[train_idx], X_np[val_idx]
            y_tr, y_val = y_np[train_idx], y_np[val_idx]

            pipeline = build_xgb_pipeline(
                params=params, strategy=strategy, random_state=random_state
            )
            pipeline.fit(X_tr, y_tr)
            y_pred = pipeline.predict(X_val)
            y_proba = pipeline.predict_proba(X_val)[:, 1]
            fold_scores.append(_compute_cv_score(y_val, y_pred, y_proba, scoring_metric))

        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=f"xgb_{strategy}_{scoring_metric}",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    if save_plot:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _plot_optuna_history(
            study=study,
            strategy=strategy,
            metric=scoring_metric,
            output_path=FIGURES_DIR / f"optuna_history_{strategy}.png",
        )

    return study.best_params, float(study.best_value), study


def _plot_optuna_history(
    study: optuna.Study, strategy: str, metric: str, output_path: Path
) -> None:
    """Grafica la evolución de los trials de Optuna y el mejor valor acumulado."""
    trials = [t for t in study.trials if t.value is not None]
    numbers = [t.number for t in trials]
    values = [t.value for t in trials]
    best_so_far = np.maximum.accumulate(values)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(numbers, values, alpha=0.65, color="#3498db", label="Valor del trial")
    ax.plot(numbers, best_so_far, color="#e74c3c", linewidth=2.2, label="Mejor valor acumulado")
    ax.set_title(
        f"Historial de Optimización Optuna — {strategy.capitalize()} ({metric.upper()})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Número de Trial")
    ax.set_ylabel(f"CV {metric.upper()}")
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
