# 🏦 Predicción de Fuga de Clientes Bancarios (Bank Churn Prediction — MLOps)

Pipeline end-to-end de Machine Learning y **MLOps** bajo arquitectura **Cookiecutter Data Science** para predecir la fuga de clientes (*Churn*) en el sector bancario. Integra un **EDA estadístico robusto**, **ingeniería de características**, **selección de variables con Boruta**, **optimización bayesiana con Optuna** (sin *data leakage* mediante `imblearn.pipeline.Pipeline`), **XGBoost**, **SHAP**, **tracking con MLflow**, **API REST con FastAPI**, **contenerización con Docker / Docker Compose** y **CI con GitHub Actions**.

---

## 📁 Estructura del Proyecto (Cookiecutter Data Science)

```text
Bank-Churn-Prediction/
├── .github/workflows/
│   └── mlops-ci.yml                  # CI/CD: pytest + validación de build Docker
├── data/
│   ├── raw/                          # Dataset crudo (Bank Customer Churn Prediction.csv)
│   ├── interim/                      # Datos intermedios
│   └── processed/                    # Splits estratificados train/test procesados
├── notebooks/
│   └── 01_eda_robusto.ipynb          # EDA completo con pruebas estadísticas y visualizaciones
├── src/
│   ├── __init__.py
│   ├── config.py                     # Rutas, semillas, parámetros de Boruta y Optuna
│   ├── utils.py                      # Logging, carga de datos y persistencia de artefactos
│   ├── features.py                   # Transformaciones originales + Feature Engineering bancario
│   ├── seleccion.py                  # Selección formal de características con Boruta
│   ├── optimizar.py                  # Optimización de hiperparámetros con Optuna + StratifiedKFold
│   ├── evaluar.py                    # Métricas, curvas ROC/PR, matriz de confusión y SHAP
│   ├── negocio.py                    # Motor de beneficio neto de retención, ROI y umbral óptimo (τ*)
│   ├── entrenar.py                   # Script CLI de entrenamiento + registro en MLflow
│   └── api.py                        # API REST con umbral óptimo y beneficio esperado (FastAPI)
├── tests/
│   └── test_pipeline.py              # Pruebas unitarias (features, motor económico y FastAPI)
├── models/
│   ├── best_model_xgb.joblib         # Pipeline ganador serializado (resampler + XGBoost)
│   ├── decision_policy.json          # Punto de corte económico óptimo (τ*) y KPIs financieros
│   └── selected_features.json        # Variables confirmadas por Boruta
├── reports/
│   ├── boruta_ranking.csv            # Ranking y decisión de Boruta por variable
│   ├── metrics_summary.json          # Resumen completo de métricas e hiperparámetros
│   └── figures/                      # Gráficos del EDA, Boruta, Optuna, ROC/PR y SHAP
├── Dockerfile                        # Imagen reproducible (entrenamiento e inferencia)
├── docker-compose.yml                # Orquestación MLOps: MLflow + Trainer + FastAPI
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🔬 Metodología y Mejoras de la Refactorización

1. **EDA Robusto (`notebooks/01_eda_robusto.ipynb`):**
   - Auditoría de calidad de datos (10,000 clientes, 0 nulos, 0 duplicados, **36.17%** con saldo cero y **20.37%** de fuga).
   - Pruebas estadísticas no paramétricas (**Mann-Whitney U**) para variables numéricas y pruebas de independencia (**Chi-cuadrado + V de Cramér**) para categóricas/binarias.
   - Mapas de calor multivariados (`country × gender`, `age × active_member`, `products_number × balance`) y matriz de correlación de Spearman.
2. **Preprocesamiento e Ingeniería de Características (`src/features.py`):**
   - Mantiene las transformaciones originales (eliminación de `customer_id` y *One-Hot Encoding* de `gender`).
   - Incorpora `country` (*One-Hot Encoding*, clave porque Alemania duplica la tasa de fuga) y 8 variables derivadas de negocio: `is_zero_balance`, `balance_to_salary_ratio`, `tenure_by_age`, `credit_score_by_age`, `balance_per_product`, `products_per_tenure`, `active_with_card` y `high_products_flag`.
3. **Selección de Características con Boruta (`src/seleccion.py`):**
   - Ajustado estrictamente sobre `X_train` para evitar fuga de datos.
   - De **21** variables candidatas, **Boruta confirmó 17** y rechazó 4 variables de ruido (`estimated_salary`, `tenure`, `country_Spain`, `credit_card`), validando las hipótesis del EDA.
4. **Optimización Bayesiana con Optuna (`src/optimizar.py`):**
   - Reemplaza `GridSearchCV` por **Optuna (`TPESampler`)** con validación cruzada estratificada (`StratifiedKFold`, 5 folds).
   - Aplica el balanceo de clases (**Random Undersampling**, **Random Oversampling** y **SMOTE**) **dentro de cada fold** mediante `imblearn.pipeline.Pipeline`, eliminando el *data leakage*.
5. **Interpretabilidad (`src/evaluar.py`):**
   - Importancia por ganancia (*Gain*) de XGBoost y análisis **SHAP (`TreeExplainer`)**.

---

## 📊 Resultados Comparativos (Test Set Estratificado, n = 2,500)

| Estrategia (Boruta + Optuna + XGBoost) | Recall (Fuga) | Precision (Fuga) | F1-Score | ROC-AUC | PR-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMOTE** *(Mejor F1 global)* | 60.1% | **65.8%** | **62.8%** | 0.872 | 0.707 | **85.5%** |
| **Random Oversampling** | 66.8% | 59.2% | **62.8%** | 0.861 | 0.712 | 83.9% |
| **Random Undersampling** *(Máximo Recall)* | **80.0%** | 49.4% | 61.1% | **0.875** | **0.721** | 79.2% |
| *Referencia versión anterior (Undersampling + GridSearch)* | *73.0%* | *47.0%* | *57.0%* | *—* | *—* | *78.0%* |

> **Lectura de negocio:**
> - **SMOTE** obtiene el mejor equilibrio general (**F1 = 62.8%**, **Precision = 65.8%**, **Accuracy = 85.5%**), ideal cuando el presupuesto de campañas de retención es acotado.
> - **Random Undersampling** detecta al **80.0%** de los clientes que fugan (**ROC-AUC = 0.875**, **PR-AUC = 0.721**), superando en +7 puntos porcentuales de Recall y +4.1 puntos de F1 a la versión original del proyecto.

---

## 💰 KPIs Económicos de Retención y Punto de Corte Óptimo ($\tau^*$)

Para traducir las probabilidades de fuga en impacto financiero accionable (`src/negocio.py`), se modela el valor anual por cliente a partir de su `balance` (spread financiero de 2.5% anual) y `products_number` (\$120/producto), frente a un costo de campaña de \$150/cliente y una tasa realista de retención efectiva del 35%. El punto de corte óptimo ($\tau^* = 0.28$) se calibra sobre probabilidades *out-of-fold* en entrenamiento (cero *data leakage*):

| Política de Campaña (Test Set, n = 2,500) | Umbral ($\tau$) | Cartera Contactada | Utilidad Neta Esperada | ROI de Campaña | Saldo en Riesgo Capturado | Saldo Retenido Esperado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Umbral Estándar** | 0.50 | 18.6% | \$201,396 | 288.7% | 61.5% | \$10.03 M |
| **Umbral Económico Óptimo ($\tau^*$)** | **0.28** | **32.6%** | **\$222,987 (+10.7%)** | **182.6%** | **78.5% (+17.0 pp)** | **\$12.81 M** |

![Optimización Económica del Punto de Corte](reports/figures/business_threshold_optimization.png)

---

## 📈 Visualizaciones Destacadas

### Selección de Características (Boruta)
![Selección de Características con Boruta](reports/figures/boruta_feature_selection.png)

### Comparativa Curvas ROC y Precision-Recall
![Curvas ROC y Precision-Recall](reports/figures/roc_pr_curves.png)

### Interpretabilidad SHAP
![SHAP Summary Plot](reports/figures/shap_summary.png)

---

## ⚙️ Arquitectura MLOps (Docker + MLflow + FastAPI + GitHub Actions)

```mermaid
flowchart LR
    A["Dataset Crudo (data/raw)"] --> B["Trainer Container (src/entrenar.py)"]
    B -->|"Boruta + Optuna + XGBoost + SHAP"| C["MLflow Server (:5000)"]
    B -->|"best_model_xgb.joblib + features"| D["Volumen Compartido (models/)"]
    D --> E["FastAPI Service (:8000)"]
    E -->|"GET /health, POST /predict, /predict/batch"| F["Cliente / Sistema Bancario"]
    G["GitHub Actions (mlops-ci.yml)"] -->|"pytest + docker build"| E
```

### Levantar el entorno MLOps con Docker Compose

```bash
# 1. Levantar MLflow UI (http://localhost:5000) y la API FastAPI (http://localhost:8000/docs)
docker compose up --build -d

# 2. (Opcional) Re-entrenar el modelo en contenedor registrando experimento y artefactos en MLflow
docker compose --profile train run --rm trainer

# 3. Probar la API de inferencia
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "credit_score": 619,
    "country": "Germany",
    "gender": "Female",
    "age": 48,
    "tenure": 2,
    "balance": 125000.0,
    "products_number": 3,
    "credit_card": 1,
    "active_member": 0,
    "estimated_salary": 95000.0
  }'
```

### Endpoints disponibles (`src/api.py`)
- `GET /health` — Healthcheck del servicio y verificación del modelo cargado.
- `POST /predict` — Scoring de riesgo de fuga individual (`churn_prediction`, `churn_probability`, `risk_tier`).
- `POST /predict/batch` — Scoring masivo por lotes (hasta 1,000 clientes por solicitud).
- `GET /docs` — Documentación interactiva Swagger UI.

---

## 🚀 Ejecución Local (sin Docker)

```bash
# 1. Clonar el repositorio
git clone https://github.com/MrPinkiePie/Bank-Churn-Prediction.git
cd Bank-Churn-Prediction

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar el pipeline completo (Feature Engineering + Boruta + Optuna + XGBoost + SHAP)
python -m src.entrenar --n-trials 40

# 4. Ejecutar pruebas automatizadas
pytest -v tests/

# 5. Levantar la API localmente
uvicorn src.api:app --reload --port 8000
```

Para explorar el análisis exploratorio detallado, abre [notebooks/01_eda_robusto.ipynb](notebooks/01_eda_robusto.ipynb) en Jupyter o VS Code.

---

*Autor: Luis Mauricio Aguirre Stornaiuolo — [LinkedIn](https://www.linkedin.com/in/mauriciostornaiuolope)*
