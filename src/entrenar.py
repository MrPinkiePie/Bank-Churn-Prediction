"""Pipeline principal de entrenamiento end-to-end para Bank Churn Prediction.

Flujo de trabajo:
    1. Carga de datos crudos (data/raw/)
    2. Preprocesamiento e ingeniería de características (src/features.py)
    3. Partición estratificada Train/Test y guardado en data/processed/
    4. Selección de características con Boruta sobre el conjunto de entrenamiento (src/seleccion.py)
    5. Optimización bayesiana de hiperparámetros con Optuna por estrategia de balanceo (src/optimizar.py)
    6. Evaluación comparativa, selección del modelo ganador y gráficos SHAP (src/evaluar.py)
    7. Persistencia del modelo final, metadatos y reportes en models/ y reports/

Uso desde la raíz del proyecto:
    python -m src.entrenar --n-trials 40
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    OPTUNA_CONFIG,
    PROCESSED_TEST_FILE,
    PROCESSED_TRAIN_FILE,
    RANDOM_STATE,
    REPORTS_DIR,
    RESAMPLING_STRATEGIES,
    TEST_SIZE,
)
from src.evaluar import (
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance_gain,
    plot_roc_pr_comparison,
    plot_shap_summary,
)
from src.features import build_features, split_features_target
from src.optimizar import build_xgb_pipeline, optimize_xgboost_optuna
from src.seleccion import run_boruta_selection
from src.utils import ensure_directories, load_raw_data, save_json, save_model, setup_logger

logger = setup_logger("entrenar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena el modelo de predicción de fuga bancaria con Boruta + Optuna + XGBoost."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=OPTUNA_CONFIG["n_trials"],
        help="Número de trials de Optuna por estrategia de balanceo.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=OPTUNA_CONFIG["scoring_metric"],
        choices=["f1", "recall", "roc_auc", "pr_auc"],
        help="Métrica objetivo de validación cruzada en Optuna.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=RESAMPLING_STRATEGIES,
        choices=["undersampling", "oversampling", "smote", "none"],
        help="Estrategias de balanceo de clases a comparar.",
    )
    parser.add_argument(
        "--skip-boruta",
        action="store_true",
        help="Si se activa, omite Boruta y entrena con todas las variables.",
    )
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", ""),
        help="URI del servidor MLflow (opcional; por defecto usa MLFLOW_TRACKING_URI).",
    )
    return parser.parse_args()


def _log_to_mlflow(
    mlflow_uri: str,
    summary: dict[str, Any],
    best_pipeline: Any,
) -> None:
    """Registra experimento, métricas, gráficos y modelo en MLflow si está configurado."""
    if not mlflow_uri:
        return
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning("MLflow no está instalado; se omite el registro en %s.", mlflow_uri)
        return

    try:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("bank-churn-prediction")
        best_strategy = summary["best_strategy"]
        best_info = summary["strategies"][best_strategy]
        best_metrics = best_info["test_metrics"]

        with mlflow.start_run(run_name=f"xgb_{best_strategy}_boruta_optuna"):
            mlflow.log_params(
                {
                    "best_strategy": best_strategy,
                    "optuna_metric": summary["optuna_metric"],
                    "optuna_n_trials": summary["optuna_n_trials"],
                    "use_boruta": summary["use_boruta"],
                    "n_features_total": summary["n_features_total"],
                    "n_features_selected": summary["n_features_selected"],
                    **{f"xgb_{k}": v for k, v in best_info["best_params"].items()},
                }
            )
            mlflow.log_metrics(
                {
                    "cv_best_score": best_info["best_cv_score"],
                    "test_accuracy": best_metrics["accuracy"],
                    "test_precision": best_metrics["precision"],
                    "test_recall": best_metrics["recall"],
                    "test_f1": best_metrics["f1_score"],
                    "test_roc_auc": best_metrics["roc_auc"],
                    "test_pr_auc": best_metrics["pr_auc"],
                }
            )
            for fig_path in FIGURES_DIR.glob("*.png"):
                mlflow.log_artifact(str(fig_path), artifact_path="figures")
            mlflow.log_artifact(str(REPORTS_DIR / "metrics_summary.json"), artifact_path="reports")
            mlflow.sklearn.log_model(best_pipeline, artifact_path="model")
        logger.info("Experimento registrado en MLflow (%s).", mlflow_uri)
    except Exception as exc:
        logger.warning("No se pudo registrar en MLflow (%s): %s", mlflow_uri, exc)


def run_training_pipeline(
    n_trials: int = OPTUNA_CONFIG["n_trials"],
    metric: str = OPTUNA_CONFIG["scoring_metric"],
    strategies: list[str] | None = None,
    use_boruta: bool = True,
    mlflow_uri: str = "",
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de entrenamiento y evaluación."""
    ensure_directories()
    strategies = strategies or RESAMPLING_STRATEGIES

    # 1. Carga y transformación de datos
    logger.info("1/6 Cargando dataset crudo...")
    raw_df = load_raw_data()
    logger.info("Dataset cargado: %d filas x %d columnas.", raw_df.shape[0], raw_df.shape[1])

    logger.info("2/6 Aplicando transformaciones e ingeniería de características...")
    featured_df = build_features(raw_df, include_engineered=True)
    X, y = split_features_target(featured_df)

    # 3. Partición estratificada Train/Test (evitando data leakage)
    logger.info("3/6 Dividiendo datos en Train/Test estratificado (test_size=%.2f)...", TEST_SIZE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    train_export = X_train.copy()
    train_export["churn"] = y_train
    test_export = X_test.copy()
    test_export["churn"] = y_test
    train_export.to_csv(PROCESSED_TRAIN_FILE, index=False)
    test_export.to_csv(PROCESSED_TEST_FILE, index=False)

    # 4. Selección de características con Boruta
    if use_boruta:
        logger.info("4/6 Ejecutando selección de características con Boruta sobre X_train...")
        selected_features, ranking_df = run_boruta_selection(X_train, y_train, save_artifacts=True)
        confirmed_count = int((ranking_df["decision"] == "Confirmed").sum())
        tentative_count = int((ranking_df["decision"] == "Tentative").sum())
        rejected_count = int((ranking_df["decision"] == "Rejected").sum())
        logger.info(
            "Boruta finalizado -> Confirmadas: %d | Tentativas: %d | Rechazadas: %d | Seleccionadas: %d",
            confirmed_count,
            tentative_count,
            rejected_count,
            len(selected_features),
        )
    else:
        logger.info("4/6 Boruta omitido. Usando las %d características disponibles.", X_train.shape[1])
        selected_features = list(X_train.columns)

    X_train_sel = X_train[selected_features].copy()
    X_test_sel = X_test[selected_features].copy()
    save_json({"selected_features": selected_features}, MODELS_DIR / "selected_features.json")

    # 5. Optimización con Optuna y evaluación por estrategia de balanceo
    logger.info(
        "5/6 Optimizando XGBoost con Optuna (%d trials, métrica=%s) para estrategias: %s",
        n_trials,
        metric,
        strategies,
    )
    results_by_strategy: dict[str, dict[str, Any]] = {}
    pipelines_by_strategy: dict[str, Any] = {}
    probas_by_strategy: dict[str, Any] = {}
    preds_by_strategy: dict[str, Any] = {}

    for strategy in strategies:
        logger.info("  -> Optimizando estrategia: '%s'...", strategy)
        best_params, best_cv_score, _ = optimize_xgboost_optuna(
            X_train=X_train_sel,
            y_train=y_train,
            strategy=strategy,
            n_trials=n_trials,
            scoring_metric=metric,
            random_state=RANDOM_STATE,
            save_plot=True,
        )

        pipeline = build_xgb_pipeline(
            params=best_params, strategy=strategy, random_state=RANDOM_STATE
        )
        pipeline.fit(X_train_sel, y_train)

        test_metrics, y_pred, y_proba = evaluate_model(pipeline, X_test_sel, y_test)
        results_by_strategy[strategy] = {
            "best_cv_score": best_cv_score,
            "best_params": best_params,
            "test_metrics": test_metrics,
        }
        pipelines_by_strategy[strategy] = pipeline
        probas_by_strategy[strategy] = y_proba
        preds_by_strategy[strategy] = y_pred

        logger.info(
            "     [%s] CV %s=%.4f | Test Recall=%.4f | Precision=%.4f | F1=%.4f | ROC-AUC=%.4f | PR-AUC=%.4f",
            strategy,
            metric,
            best_cv_score,
            test_metrics["recall"],
            test_metrics["precision"],
            test_metrics["f1_score"],
            test_metrics["roc_auc"],
            test_metrics["pr_auc"],
        )

    # 6. Selección del modelo ganador (mejor F1 en test balanceando Recall y Precision)
    best_strategy = max(
        results_by_strategy.keys(),
        key=lambda s: results_by_strategy[s]["test_metrics"]["f1_score"],
    )
    best_pipeline = pipelines_by_strategy[best_strategy]
    best_xgb_model = best_pipeline.named_steps["classifier"]

    logger.info(
        "6/6 Estrategia ganadora: '%s' (F1=%.4f, Recall=%.4f, Precision=%.4f, ROC-AUC=%.4f)",
        best_strategy,
        results_by_strategy[best_strategy]["test_metrics"]["f1_score"],
        results_by_strategy[best_strategy]["test_metrics"]["recall"],
        results_by_strategy[best_strategy]["test_metrics"]["precision"],
        results_by_strategy[best_strategy]["test_metrics"]["roc_auc"],
    )

    # Guardar modelo ganador, métricas y gráficos diagnósticos + SHAP
    save_model(best_pipeline, MODELS_DIR / "best_model_xgb.joblib")
    plot_confusion_matrix(y_test, preds_by_strategy[best_strategy], best_strategy)
    plot_roc_pr_comparison(y_test, probas_by_strategy)
    plot_feature_importance_gain(best_xgb_model, selected_features)
    plot_shap_summary(best_xgb_model, X_test_sel)

    summary = {
        "best_strategy": best_strategy,
        "optuna_metric": metric,
        "optuna_n_trials": n_trials,
        "use_boruta": use_boruta,
        "n_features_total": int(X.shape[1]),
        "n_features_selected": len(selected_features),
        "selected_features": selected_features,
        "strategies": results_by_strategy,
    }
    save_json(summary, REPORTS_DIR / "metrics_summary.json")
    _log_to_mlflow(mlflow_uri=mlflow_uri, summary=summary, best_pipeline=best_pipeline)
    logger.info("Pipeline completado exitosamente. Artefactos guardados en %s y %s.", MODELS_DIR, FIGURES_DIR)
    return summary


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        n_trials=args.n_trials,
        metric=args.metric,
        strategies=args.strategies,
        use_boruta=not args.skip_boruta,
        mlflow_uri=args.mlflow_uri,
    )
