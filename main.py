"""One-command runner for the end-to-end Retail Data Science pipeline."""

from __future__ import annotations

import json

from src.config import METRICS_SUMMARY_PATH, ensure_directories
from src.data_prep import clean_transactions, load_raw_data
from src.eda_visuals import run_eda
from src.modeling import (
    build_churn_dataset,
    train_and_evaluate_churn,
    train_and_evaluate_daily_forecast,
)
from src.rfm_segmentation import run_rfm_analysis


def main() -> None:
    """Run data cleaning, EDA, RFM segmentation, churn modeling, and forecasting."""
    ensure_directories()
    print("[1/5] Loading raw dataset...")
    raw_df = load_raw_data(use_csv_cache=True)

    print("[2/5] Auditing and cleaning transactions...")
    sales_df, cancellations_df, audit_stats = clean_transactions(raw_df, save_outputs=True)

    print("[3/5] Running Exploratory Data Analysis & saving figures...")
    eda_kpis = run_eda(sales_df, cancellations_df)

    print("[4/5] Running RFM Segmentation & K-Means clustering...")
    _, rfm_summary = run_rfm_analysis(sales_df)

    print("[5/5] Training Churn Prediction & Daily Revenue Forecasting models...")
    churn_df = build_churn_dataset(sales_df, cancellations_df)
    churn_summary = train_and_evaluate_churn(churn_df)
    forecast_summary = train_and_evaluate_daily_forecast(sales_df)

    summary = {
        "data_audit": audit_stats,
        "eda_kpis": eda_kpis,
        "rfm_segmentation": rfm_summary,
        "churn_modeling": churn_summary,
        "daily_revenue_forecast": forecast_summary,
    }
    METRICS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Pipeline completed successfully. Summary saved to {METRICS_SUMMARY_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
