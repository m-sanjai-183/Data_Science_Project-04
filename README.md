# Real-World Retail Data Science Project

End-to-end applied data science project on the **UCI Online Retail Dataset** (`541,909` real-world e-commerce transactions from a UK-based giftware wholesaler, Dec 2010 – Dec 2011).

## Key Features
- **Data Quality Audit & Domain Cleaning**: Deduplication (`5,268` rows), cancellation tracking (`C` invoices), non-positive price/quantity filtering, and removal of non-merchandise service codes (`POST`, `DOT`, `M`, `BANK CHARGES`, etc.).
- **Exploratory Data Analysis & Cohort Retention**: Revenue seasonality, weekday/hourly order density heatmaps, international market concentration, top SKUs, and monthly customer acquisition cohort retention.
- **RFM Segmentation & K-Means Clustering**: Quartile RFM scoring across `4,334` identified customers paired with Elbow & Silhouette-validated K-Means clustering (`k = 4`).
- **Predictive Modeling (Zero Data Leakage)**:
  - **90-Day Customer Churn Prediction**: Compares Logistic Regression, Random Forest, and HistGradientBoosting on a strict temporal cutoff (`2011-09-10`) with ROC-AUC, PR-AUC, Confusion Matrix, and Permutation Importance.
  - **Daily Store Revenue Forecasting**: Compares Ridge Regression, Random Forest, and Gradient Boosting on a 55-day temporal holdout (`2011-10-15` to `2011-12-08`).

## Project Structure
```
├── data/
│   ├── raw/                  # UCI Online Retail Excel + cached CSV
│   └── processed/            # Clean transactions, cancellations, RFM & churn datasets
├── notebooks/
│   └── retail_end_to_end_analysis.ipynb   # Executed notebook with inline visuals & narrative
├── reports/
│   ├── figures/              # 9 high-resolution analytical & model evaluation plots
│   ├── EXECUTIVE_SUMMARY.md  # Full findings, metrics tables & business recommendations
│   └── metrics_summary.json  # Machine-readable audit, EDA, RFM, and model metrics
├── src/
│   ├── config.py             # Paths, constants, temporal split dates
│   ├── data_prep.py          # Loading, auditing, cleaning
│   ├── eda_visuals.py        # Business KPIs & 4 EDA figures
│   ├── rfm_segmentation.py   # RFM scoring, K-Means clustering & 2 figures
│   └── modeling.py           # Churn prediction, daily revenue forecast & 3 figures
├── main.py                   # One-command pipeline runner
└── requirements.txt
```

## How to Run
```powershell
.\.venv\Scripts\python.exe main.py
```
Or open and run `notebooks/retail_end_to_end_analysis.ipynb`.

## Headline Results
- **Clean Merchandise Revenue**: `£10,247,905.13` across `19,773` orders (`£518.28` average order value, `85.14%` UK share).
- **Pareto Concentration**: `1,311` **Champions** (`30.2%` of customers) generate **72.86%** (`£6.37M`) of identified customer revenue.
- **Churn Prediction**: `Random Forest` achieves **0.7211** holdout ROC-AUC (`Logistic Regression` achieves **0.7515** 5-fold CV ROC-AUC & **0.6576** F1); top drivers are `recency_days`, `unique_products`, and `active_months`.
- **Daily Revenue Forecast**: `Random Forest` achieves **R² = 0.5993** (`MAE = £10,665`) over the 55-day Q4 holdout.

See [reports/EXECUTIVE_SUMMARY.md](reports/EXECUTIVE_SUMMARY.md) for full details.
