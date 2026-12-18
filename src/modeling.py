"""Predictive modeling: Customer Churn Classification & Daily Revenue Forecasting."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CHURN_CUTOFF_DATE,
    CHURN_FEATURES_PATH,
    FIGURES_DIR,
    FORECAST_CUTOFF_DATE,
    PALETTE,
    RANDOM_STATE,
    ensure_directories,
)

sns.set_theme(style="whitegrid", context="notebook")


def build_churn_dataset(
    sales_df: pd.DataFrame, cancellations_df: pd.DataFrame
) -> pd.DataFrame:
    """Create leakage-free customer features from observation window and 90-day churn target."""
    cutoff = pd.Timestamp(CHURN_CUTOFF_DATE)
    cust_sales = sales_df.dropna(subset=["CustomerID"]).copy()

    obs_sales = cust_sales[cust_sales["InvoiceDate"] < cutoff].copy()
    fut_sales = cust_sales[cust_sales["InvoiceDate"] >= cutoff].copy()
    obs_cancel = cancellations_df[cancellations_df["InvoiceDate"] < cutoff].copy()

    # Order-level table within observation window
    obs_orders = (
        obs_sales.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(
            OrderDate=("InvoiceDate", "min"),
            OrderRevenue=("TotalPrice", "sum"),
            OrderUnits=("Quantity", "sum"),
        )
        .sort_values(["CustomerID", "OrderDate"])
    )

    # Inter-purchase interval for repeat buyers
    obs_orders["PrevOrderDate"] = obs_orders.groupby("CustomerID")["OrderDate"].shift(1)
    obs_orders["DaysSincePrev"] = (
        obs_orders["OrderDate"] - obs_orders["PrevOrderDate"]
    ).dt.total_seconds() / 86400.0

    recent_60d_start = cutoff - pd.Timedelta(days=60)
    recent_spend = (
        obs_sales[obs_sales["InvoiceDate"] >= recent_60d_start]
        .groupby("CustomerID")["TotalPrice"]
        .sum()
        .rename("recent_60d_spend")
    )

    cancel_counts = (
        obs_cancel.groupby("CustomerID")["InvoiceNo"]
        .nunique()
        .rename("cancelled_orders_count")
    )

    feats = (
        obs_sales.groupby("CustomerID", as_index=False)
        .agg(
            last_purchase=("InvoiceDate", "max"),
            first_purchase=("InvoiceDate", "min"),
            frequency_orders=("InvoiceNo", "nunique"),
            monetary_total=("TotalPrice", "sum"),
            unique_products=("StockCode", "nunique"),
            total_units=("Quantity", "sum"),
            active_months=("YearMonth", "nunique"),
            country=("Country", "first"),
        )
    )

    order_stats = obs_orders.groupby("CustomerID", as_index=False).agg(
        avg_order_value=("OrderRevenue", "mean"),
        std_order_value=("OrderRevenue", "std"),
        avg_basket_size=("OrderUnits", "mean"),
        avg_days_between_orders=("DaysSincePrev", "mean"),
    )

    feats = feats.merge(order_stats, on="CustomerID", how="left")
    feats = feats.merge(recent_spend, on="CustomerID", how="left")
    feats = feats.merge(cancel_counts, on="CustomerID", how="left")

    feats["recent_60d_spend"] = feats["recent_60d_spend"].fillna(0.0)
    feats["cancelled_orders_count"] = feats["cancelled_orders_count"].fillna(0)
    feats["std_order_value"] = feats["std_order_value"].fillna(0.0)

    feats["recency_days"] = (cutoff - feats["last_purchase"]).dt.total_seconds() / 86400.0
    feats["tenure_days"] = (
        (feats["last_purchase"] - feats["first_purchase"]).dt.total_seconds() / 86400.0
    ) + 1.0
    feats["recent_60d_spend_ratio"] = feats["recent_60d_spend"] / feats["monetary_total"].clip(lower=1e-6)
    feats["cancellation_rate"] = feats["cancelled_orders_count"] / (
        feats["frequency_orders"] + feats["cancelled_orders_count"]
    )
    feats["is_uk"] = (feats["country"] == "United Kingdom").astype(int)
    feats["is_repeat_buyer"] = (feats["frequency_orders"] > 1).astype(int)

    # For single-purchase customers, impute inter-purchase interval with recency_days
    feats["avg_days_between_orders"] = feats["avg_days_between_orders"].fillna(
        feats["recency_days"]
    )

    active_future_customers = set(fut_sales["CustomerID"].unique())
    feats["is_churned"] = (~feats["CustomerID"].isin(active_future_customers)).astype(int)

    feats.to_csv(CHURN_FEATURES_PATH, index=False)
    return feats


def train_and_evaluate_churn(churn_df: pd.DataFrame) -> dict[str, object]:
    """Train 3 classifiers on temporal split customer features and evaluate on holdout."""
    ensure_directories()
    feature_cols = [
        "recency_days",
        "frequency_orders",
        "monetary_total",
        "avg_order_value",
        "std_order_value",
        "tenure_days",
        "active_months",
        "avg_days_between_orders",
        "unique_products",
        "total_units",
        "avg_basket_size",
        "is_uk",
        "is_repeat_buyer",
        "cancelled_orders_count",
        "cancellation_rate",
        "recent_60d_spend_ratio",
    ]

    X = churn_df[feature_cols]
    y = churn_df["is_churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                feature_cols,
            )
        ]
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=8,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        max_depth=5,
                        learning_rate=0.05,
                        min_samples_leaf=20,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: dict[str, dict[str, float]] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        results[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        }

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, roc_auc)
        pr_curves[name] = (rec, prec, pr_auc)

    best_name = max(results, key=lambda n: results[n]["test_roc_auc"])
    best_pipe = fitted_models[best_name]
    best_pred = (best_pipe.predict_proba(X_test)[:, 1] >= 0.50).astype(int)
    cm = confusion_matrix(y_test, best_pred)

    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=15,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    _plot_churn_roc_pr(roc_curves, pr_curves, float(y_test.mean()))
    _plot_churn_confusion_importance(cm, importance_df.head(10), best_name)

    return {
        "observation_cutoff": CHURN_CUTOFF_DATE,
        "total_eligible_customers": int(len(churn_df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "churn_rate_pct": round(100.0 * float(y.mean()), 2),
        "best_model": best_name,
        "models": results,
        "top_5_churn_features": [
            {
                "feature": r["feature"],
                "roc_auc_drop": round(float(r["importance_mean"]), 4),
            }
            for _, r in importance_df.head(5).iterrows()
        ],
    }


def _plot_churn_roc_pr(
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    baseline_churn: float,
) -> None:
    colors = [PALETTE["neutral"], PALETTE["secondary"], PALETTE["primary"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))

    for (name, (fpr, tpr, auc_val)), color in zip(roc_curves.items(), colors):
        ax1.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {auc_val:.3f})")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Baseline")
    ax1.set_title("Customer Churn ROC Curves (90-Day Holdout)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True)

    for (name, (rec, prec, ap_val)), color in zip(pr_curves.items(), colors):
        ax2.plot(rec, prec, lw=2.2, color=color, label=f"{name} (AP = {ap_val:.3f})")
    ax2.axhline(baseline_churn, linestyle="--", color="gray", lw=1.2, label=f"No-Skill ({baseline_churn:.2f})")
    ax2.set_title("Precision-Recall Curves (Churn Prediction)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall", fontweight="bold")
    ax2.set_ylabel("Precision", fontweight="bold")
    ax2.legend(loc="lower left", frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_churn_model_comparison_roc_pr.png", dpi=160)
    plt.close(fig)


def _plot_churn_confusion_importance(
    cm: np.ndarray, top_imp: pd.DataFrame, best_name: str
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.3]})

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Predicted Label", fontweight="bold")
    ax1.set_ylabel("Actual Label", fontweight="bold")

    ordered = top_imp.iloc[::-1]
    ax2.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"],
        color=PALETTE["primary"],
        alpha=0.88,
        capsize=3,
    )
    ax2.set_title("Top 10 Churn Drivers (Permutation Importance)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Mean ROC-AUC Drop on Permutation", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_churn_confusion_importance.png", dpi=160)
    plt.close(fig)


def train_and_evaluate_daily_forecast(sales_df: pd.DataFrame) -> dict[str, object]:
    """Forecast daily store revenue on temporal holdout using lag and calendar features."""
    ensure_directories()
    # Exclude partial final day 2011-12-09 for clean full-day forecasting
    daily_raw = (
        sales_df[sales_df["InvoiceDateOnly"] < pd.Timestamp("2011-12-09")]
        .groupby("InvoiceDateOnly", as_index=False)["TotalPrice"]
        .sum()
        .rename(columns={"InvoiceDateOnly": "Date", "TotalPrice": "Revenue"})
    )

    full_dates = pd.DataFrame(
        {"Date": pd.date_range(daily_raw["Date"].min(), daily_raw["Date"].max(), freq="D")}
    )
    daily = full_dates.merge(daily_raw, on="Date", how="left").fillna({"Revenue": 0.0})

    # Active trading days (UK store has no Saturday dispatches)
    daily["DayOfWeek"] = daily["Date"].dt.dayofweek
    daily["Month"] = daily["Date"].dt.month
    daily["DayOfMonth"] = daily["Date"].dt.day
    daily["IsSaturday"] = (daily["DayOfWeek"] == 5).astype(int)

    # Strictly causal shifted lag and rolling features
    daily["Lag1"] = daily["Revenue"].shift(1)
    daily["Lag7"] = daily["Revenue"].shift(7)
    daily["Lag14"] = daily["Revenue"].shift(14)
    daily["RollMean7"] = daily["Revenue"].shift(1).rolling(7).mean()
    daily["RollStd7"] = daily["Revenue"].shift(1).rolling(7).std()
    daily["RollMean28"] = daily["Revenue"].shift(1).rolling(28).mean()

    model_df = daily.dropna().copy()
    cutoff = pd.Timestamp(FORECAST_CUTOFF_DATE)
    train_df = model_df[model_df["Date"] < cutoff]
    test_df = model_df[model_df["Date"] >= cutoff]

    feat_cols = [
        "DayOfWeek",
        "Month",
        "DayOfMonth",
        "IsSaturday",
        "Lag1",
        "Lag7",
        "Lag14",
        "RollMean7",
        "RollStd7",
        "RollMean28",
    ]
    X_train, y_train = train_df[feat_cols], train_df["Revenue"]
    X_test, y_test = test_df[feat_cols], test_df["Revenue"]

    regressors = {
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    reg_results: dict[str, dict[str, float]] = {}
    preds: dict[str, np.ndarray] = {}

    for name, reg in regressors.items():
        reg.fit(X_train, y_train)
        y_hat = np.clip(reg.predict(X_test), a_min=0.0, a_max=None)
        preds[name] = y_hat
        reg_results[name] = {
            "test_mae_gbp": round(float(mean_absolute_error(y_test, y_hat)), 2),
            "test_rmse_gbp": round(float(root_mean_squared_error(y_test, y_hat)), 2),
            "test_r2": round(float(r2_score(y_test, y_hat)), 4),
        }

    best_reg_name = min(reg_results, key=lambda n: reg_results[n]["test_rmse_gbp"])
    _plot_daily_forecast(test_df["Date"], y_test, preds[best_reg_name], best_reg_name)

    return {
        "forecast_cutoff": FORECAST_CUTOFF_DATE,
        "train_days": int(len(train_df)),
        "test_days": int(len(test_df)),
        "best_model": best_reg_name,
        "models": reg_results,
    }


def _plot_daily_forecast(
    dates: pd.Series, actual: pd.Series, predicted: np.ndarray, model_name: str
) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(dates, actual / 1e3, marker="o", ms=4, lw=2.0, color=PALETTE["primary"], label="Actual Daily Revenue")
    ax.plot(
        dates,
        predicted / 1e3,
        marker="x",
        ms=4.5,
        lw=2.0,
        linestyle="--",
        color=PALETTE["accent"],
        label=f"Predicted ({model_name})",
    )
    ax.set_title(
        f"Daily Revenue Forecasting Holdout Evaluation ({model_name})",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Date", fontweight="bold")
    ax.set_ylabel("Daily Revenue (£ Thousands)", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}k"))
    ax.legend(loc="upper left", frameon=True)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_daily_revenue_forecast.png", dpi=160)
    plt.close(fig)
