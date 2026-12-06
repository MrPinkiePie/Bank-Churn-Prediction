"""Motor de decisión económica para Bank Churn Prediction.

Traduce las probabilidades de fuga del modelo a KPIs financieros de negocio:
- Valor anual estimado por cliente (margen financiero sobre saldo + ingresos por productos).
- Beneficio neto esperado de campañas de retención y ROI.
- Optimización del punto de corte (umbral tau*) mediante probabilidades out-of-fold
  para evitar data leakage y maximizar la utilidad neta incremental.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import BUSINESS_CONFIG, FIGURES_DIR


def estimate_client_annual_value(
    df: pd.DataFrame, config: dict[str, Any] | None = None
) -> np.ndarray:
    """Estima el valor financiero anual por cliente a partir de `balance` y `products_number`."""
    cfg = {**BUSINESS_CONFIG, **(config or {})}
    balance = pd.to_numeric(df["balance"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    products = pd.to_numeric(df["products_number"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    return balance * cfg["net_interest_margin"] + products * cfg["annual_fee_per_product"]


def evaluate_retention_policy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    client_values: np.ndarray,
    balances: np.ndarray,
    threshold: float,
    config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Evalúa el impacto financiero de contactar a clientes con `y_proba >= threshold`."""
    cfg = {**BUSINESS_CONFIG, **(config or {})}
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    client_values = np.asarray(client_values, dtype=float)
    balances = np.asarray(balances, dtype=float)

    contacted = y_proba >= threshold
    tp_mask = contacted & (y_true == 1)
    fp_mask = contacted & (y_true == 0)
    churn_mask = y_true == 1

    n_contacted = int(contacted.sum())
    campaign_spend = float(n_contacted * cfg["campaign_cost_per_client"])
    expected_retained_value = float(
        (client_values[tp_mask] * cfg["retention_success_rate"]).sum()
    )
    net_profit = expected_retained_value - campaign_spend
    roi_pct = float((net_profit / campaign_spend) * 100.0) if campaign_spend > 0 else 0.0

    total_balance_at_risk = float(balances[churn_mask].sum())
    captured_balance_at_risk = float(balances[tp_mask].sum())
    expected_retained_balance = float(captured_balance_at_risk * cfg["retention_success_rate"])
    balance_at_risk_captured_pct = (
        float((captured_balance_at_risk / total_balance_at_risk) * 100.0)
        if total_balance_at_risk > 0
        else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "clients_contacted": n_contacted,
        "pct_portfolio_contacted": round(float(contacted.mean() * 100.0), 2),
        "true_positives": int(tp_mask.sum()),
        "false_positives": int(fp_mask.sum()),
        "campaign_spend_usd": round(campaign_spend, 2),
        "expected_retained_margin_usd": round(expected_retained_value, 2),
        "expected_net_profit_usd": round(net_profit, 2),
        "campaign_roi_pct": round(roi_pct, 2),
        "total_balance_at_risk_usd": round(total_balance_at_risk, 2),
        "balance_at_risk_captured_usd": round(captured_balance_at_risk, 2),
        "expected_retained_balance_usd": round(expected_retained_balance, 2),
        "balance_at_risk_captured_pct": round(balance_at_risk_captured_pct, 2),
    }


def optimize_profit_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    client_values: np.ndarray,
    balances: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Encuentra el umbral tau* que maximiza la utilidad neta esperada de retención."""
    cfg = {**BUSINESS_CONFIG, **(config or {})}
    thresholds = np.linspace(
        cfg["threshold_grid_min"],
        cfg["threshold_grid_max"],
        cfg["threshold_grid_steps"],
    )

    curve_rows = [
        evaluate_retention_policy(y_true, y_proba, client_values, balances, float(t), cfg)
        for t in thresholds
    ]
    curve_df = pd.DataFrame(curve_rows)
    best_idx = int(curve_df["expected_net_profit_usd"].idxmax())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def plot_retention_profit_curve(
    curve_df: pd.DataFrame,
    optimal_threshold: float,
    output_path: Path = FIGURES_DIR / "business_threshold_optimization.png",
) -> None:
    """Grafica la Utilidad Neta Esperada y el ROI de campaña en función del umbral de decisión."""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(
        curve_df["threshold"],
        curve_df["expected_net_profit_usd"] / 1_000.0,
        color="#27ae60",
        linewidth=2.4,
        label="Utilidad Neta Esperada (miles USD)",
    )
    ax1.axvline(
        0.50,
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.5,
        label="Umbral estándar (0.50)",
    )
    ax1.axvline(
        optimal_threshold,
        color="#e74c3c",
        linestyle="-",
        linewidth=2.0,
        label=f"Umbral económico óptimo (τ* = {optimal_threshold:.2f})",
    )
    ax1.set_xlabel("Umbral de Probabilidad de Fuga (τ)")
    ax1.set_ylabel("Utilidad Neta Esperada (miles USD)", color="#27ae60", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#27ae60")
    ax1.grid(linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(
        curve_df["threshold"],
        curve_df["campaign_roi_pct"],
        color="#2980b9",
        linestyle=":",
        linewidth=2.0,
        label="ROI de Campaña (%)",
    )
    ax2.set_ylabel("ROI de Campaña (%)", color="#2980b9", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2980b9")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)
    plt.title(
        "Optimización Económica del Punto de Corte — Beneficio Neto de Retención y ROI",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
