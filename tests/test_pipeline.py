"""Pruebas unitarias e integración para el pipeline y la API FastAPI de Bank Churn."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.features import build_features
from src.negocio import evaluate_retention_policy, optimize_profit_threshold


def test_business_retention_profit_engine() -> None:
    y_true = [1, 1, 0, 0]
    y_proba = [0.85, 0.65, 0.30, 0.10]
    values = [4000.0, 2500.0, 1000.0, 500.0]
    balances = [150000.0, 90000.0, 30000.0, 0.0]

    tau_opt, curve = optimize_profit_threshold(y_true, y_proba, values, balances)
    assert 0.1 <= tau_opt <= 0.9
    assert not curve.empty

    kpis = evaluate_retention_policy(y_true, y_proba, values, balances, threshold=tau_opt)
    assert kpis["expected_net_profit_usd"] > 0
    assert kpis["campaign_roi_pct"] > 0
    assert kpis["balance_at_risk_captured_pct"] == 100.0


def _sample_customer_dict() -> dict:
    return {
        "credit_score": 619,
        "country": "Germany",
        "gender": "Female",
        "age": 48,
        "tenure": 2,
        "balance": 125000.0,
        "products_number": 3,
        "credit_card": 1,
        "active_member": 0,
        "estimated_salary": 95000.0,
    }


def test_build_features_preserves_original_and_adds_engineered() -> None:
    df = pd.DataFrame(
        [
            {"customer_id": 15634602, **_sample_customer_dict(), "churn": 1},
            {
                "customer_id": 15647311,
                "credit_score": 720,
                "country": "France",
                "gender": "Male",
                "age": 32,
                "tenure": 5,
                "balance": 0.0,
                "products_number": 2,
                "credit_card": 1,
                "active_member": 1,
                "estimated_salary": 60000.0,
                "churn": 0,
            },
        ]
    )

    out = build_features(df, include_engineered=True)

    assert "customer_id" not in out.columns
    assert "gender_Female" in out.columns
    assert "gender_Male" in out.columns
    assert "country_Germany" in out.columns
    assert "is_zero_balance" in out.columns
    assert "balance_to_salary_ratio" in out.columns
    assert "high_products_flag" in out.columns
    assert int(out.loc[1, "is_zero_balance"]) == 1
    assert int(out.loc[0, "high_products_flag"]) == 1


def test_api_health_and_predictions() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["n_features"] > 0

        # Predicción individual
        resp = client.post("/predict", json=_sample_customer_dict())
        assert resp.status_code == 200
        pred_data = resp.json()
        assert pred_data["churn_prediction"] in (0, 1)
        assert 0.0 <= pred_data["churn_probability"] <= 1.0
        assert pred_data["risk_tier"] in ("Bajo", "Medio", "Alto")

        # Predicción por lote
        batch_resp = client.post(
            "/predict/batch",
            json={"customers": [_sample_customer_dict(), _sample_customer_dict()]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total"] == 2
        assert len(batch_data["predictions"]) == 2
