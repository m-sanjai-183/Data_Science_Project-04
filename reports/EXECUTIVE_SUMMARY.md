# Retail E-Commerce Data Science — Executive Summary

**Dataset:** UCI Online Retail Dataset (ID 352) — UK-based online giftware & wholesale retailer (`2010-12-01` to `2011-12-09`)

---

## 1. Data Quality & Scope
| Metric | Value |
|---|---|
| Raw Transaction Rows | 541,909 |
| Exact Duplicate Rows Removed | 5,268 |
| Cancellation Rows (`C` prefix) | 9,288 |
| Non-Positive Quantity Rows | 10,624 |
| Non-Positive UnitPrice Rows | 2,517 |
| Non-Merchandise Service Rows (`POST`, `DOT`, `M`, etc.) | 2,916 |
| Missing `CustomerID` (Guest Checkouts) | 135,080 |
| **Clean Completed Merchandise Rows** | **522,568** (391,150 identified + 131,418 guest) |
| **Clean Total Revenue** | **£10,247,905.13** across **19,773** orders and **3,912** SKUs |
| **Identified Customers** | **4,334** across **38** raw countries |

---

## 2. Exploratory Data Analysis & Retention Insights
- **Revenue & Order Growth**: Strong Q4 seasonal surge starting September 2011 (`£1.03M`), peaking in **November 2011 at £1,452,115.98** (vs. £508k in Feb 2011). Note that `2011-12` is a partial month covering Dec 1–9 (`£614k`).
- **Order Economics**: Mean Order Value is **£518.28** (median **£302.20**), with an average basket of **281.3 units**—reflecting a heavily B2B/wholesale buyer base alongside retail shoppers.
- **Trading Cadence**: Orders concentrate strictly on weekdays (Tue–Thu peak at **12:00 PM**; Thursday alone generates **£2.13M**), with **zero Saturday dispatches** and lower Sunday volume (`£0.80M`).
- **Geographic Concentration**: The **United Kingdom drives 85.14%** of total revenue. Top international markets are **Netherlands (£283,889)**, **EIRE (£270,851)**, **Germany (£205,381)**, **France (£184,493)**, and **Australia (£138,104)**.
- **Cohort Retention**: Average Month-1 retention is **20.43%** and Month-3 retention is **23.26%**, with the Dec 2010 founding cohort sustaining **32%–50%** monthly repeat rates throughout 2011.
- **Cancellations**: Identified customers exhibit an **15.53%** order-level cancellation rate (`8,506` clean cancelled line items).

![Monthly Revenue & Orders](figures/01_monthly_revenue_orders.png)
![Cohort Retention Heatmap](figures/04_cohort_retention_heatmap.png)

---

## 3. Customer Segmentation (RFM + K-Means Clustering)
Quartile RFM scoring (`4,334` identified customers) reveals an extreme Pareto revenue distribution:

| Segment | Customers | Revenue (£) | Revenue Share | Avg Recency (Days) | Avg Frequency | Avg Monetary (£) |
|---|---:|---:|---:|---:|---:|---:|
| **Champions** | 1,311 (30.2%) | £6,366,250 | **72.86%** | 16.9 | 9.34 | £4,856 |
| **Loyal Customers** | 768 (17.7%) | £1,094,510 | 12.53% | 94.8 | 4.03 | £1,425 |
| **Recent / Potential** | 651 (15.0%) | £488,353 | 5.59% | 24.9 | 1.44 | £750 |
| **Hibernating / Lost** | 976 (22.5%) | £450,182 | 5.15% | 243.7 | 1.31 | £461 |
| **At Risk** | 628 (14.5%) | £337,932 | 3.87% | 83.9 | 1.34 | £538 |

Unsupervised **K-Means clustering** on `log1p`-transformed, standardized RFM features independently confirmed **k = 4** optimal clusters (Silhouette Score = **0.3381**): *High-Value VIPs*, *Growing Regulars*, *Occasional Buyers*, and *Low-Value / Lapsed*.

![RFM Segments Overview](figures/06_rfm_segments_overview.png)

---

## 4. Predictive Modeling Results

### A. 90-Day Customer Churn Prediction (Strict Temporal Split)
- **Setup**: Observed `3,368` active customers from `2010-12-01` to `2011-09-09` using 16 behavioral features (RFM, inter-purchase interval, basket breadth, cancellation rate, 60-day spend momentum) to predict 90-day churn (`2011-09-10` to `2011-12-09`; **43.02%** churn rate). Evaluated on a 20% stratified holdout (`674` customers) + 5-fold CV.

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.7439 ± 0.0192 | **0.7211** | 0.6201 | 0.6513 | 0.5753 | 0.7241 | 0.6412 |
| **Logistic Regression** | **0.7515 ± 0.0206** | 0.7179 | **0.6239** | **0.6632** | 0.5845 | **0.7517** | **0.6576** |
| **HistGradientBoosting** | 0.7168 ± 0.0136 | 0.7158 | 0.6165 | 0.6499 | **0.5860** | 0.6345 | 0.6093 |

- **Top Churn Drivers (Permutation Importance)**: `recency_days`, `unique_products` (SKU breadth), `active_months`, `recent_60d_spend_ratio`, and `tenure_days`.

![Churn Confusion Matrix & Feature Importance](figures/08_churn_confusion_importance.png)

### B. Daily Store Revenue Forecasting (55-Day Temporal Holdout)
- **Setup**: Train on `290` days before `2011-10-15`; forecast `55` holdout days (`2011-10-15` to `2011-12-08`) using strictly causal lag (`1d, 7d, 14d`), rolling (`7d, 28d`), and calendar features.

| Model | Test MAE (£) | Test RMSE (£) | Test R² |
|---|---:|---:|---:|
| **Random Forest** | **£10,665.48** | **£15,757.34** | **0.5993** |
| **Ridge Regression** | £13,438.31 | £17,617.27 | 0.4991 |
| **Gradient Boosting** | £13,416.21 | £18,999.72 | 0.4174 |

![Daily Revenue Forecast](figures/09_daily_revenue_forecast.png)

---

## 5. Strategic Business Recommendations
1. **VIP Retention Program for Champions**: Protecting the `1,311` Champions generating **72.86%** of customer revenue via dedicated wholesale account tiers and Q4 inventory reservations yields the highest ROI.
2. **Proactive Churn Triggers**: Trigger automated re-engagement campaigns when a customer's `recency_days` crosses 45–60 days or their SKU breadth (`unique_products`) drops—catching `72.4%–75.2%` of likely churners before they lapse.
3. **Campaign & Fulfillment Scheduling**: Align email promotions to **Tuesday–Thursday mornings (10:00–13:00)** and scale warehouse capacity ahead of the September–November Q4 surge.
4. **Targeted EU/International Growth**: Replicate UK wholesale bundles in Netherlands, Ireland (EIRE), Germany, and France, where per-customer order values are already high.
