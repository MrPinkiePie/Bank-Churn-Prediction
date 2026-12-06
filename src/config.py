"""Configuración centralizada del proyecto Bank Churn Prediction."""

from pathlib import Path

# Rutas principales (estructura Cookiecutter Data Science)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_FILE = RAW_DATA_DIR / "Bank Customer Churn Prediction.csv"
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / "train_features.csv"
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / "test_features.csv"

# Columnas del dataset original
ID_COL = "customer_id"
TARGET_COL = "churn"

CATEGORICAL_COLS = ["gender", "country"]
NUMERIC_COLS = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
]

# Reproducibilidad y partición
RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

# Configuración de Boruta (selección de características)
BORUTA_CONFIG = {
    "n_estimators": "auto",
    "max_iter": 100,
    "alpha": 0.05,
    "perc": 100,
    "rf_max_depth": 6,
    "include_tentative": True,
    "random_state": RANDOM_STATE,
}

# Configuración de Optuna (optimización de hiperparámetros)
OPTUNA_CONFIG = {
    "n_trials": 40,
    "timeout": None,
    "cv_folds": CV_FOLDS,
    "scoring_metric": "f1",  # Balance entre Recall y Precision en clase minoritaria
    "random_state": RANDOM_STATE,
}

# Estrategias de balanceo a comparar (conservando el enfoque original)
RESAMPLING_STRATEGIES = ["undersampling", "oversampling", "smote"]

# Parámetros económicos para KPIs de negocio y optimización de umbral (Beneficio Neto de Retención)
BUSINESS_CONFIG = {
    "net_interest_margin": 0.025,       # Spread financiero anual estimado sobre saldo (2.5%)
    "annual_fee_per_product": 120.0,    # Ingreso anual promedio por producto contratado (USD)
    "campaign_cost_per_client": 150.0,  # Costo de contacto + incentivo de retención (USD)
    "retention_success_rate": 0.35,     # Probabilidad efectiva de retener a un churner contactado (35%)
    "threshold_grid_min": 0.10,
    "threshold_grid_max": 0.90,
    "threshold_grid_steps": 81,
}
