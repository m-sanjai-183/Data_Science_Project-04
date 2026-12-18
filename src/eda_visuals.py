"""Exploratory Data Analysis KPIs and publication-grade visualizations."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, PALETTE, ensure_directories

sns.set_theme(style="whitegrid", context="notebook")


def compute_eda_kpis(
    sales_df: pd.DataFrame, cancellations_df: pd.DataFrame
) -> dict[str, object]:
    """Compute core business KPIs across revenue, orders, geography, and cohorts."""
    total_revenue = float(sales_df["TotalPrice"].sum())
    order_totals = sales_df.groupby("InvoiceNo", as_index=False).agg(
        OrderRevenue=("TotalPrice", "sum"),
        OrderUnits=("Quantity", "sum"),
        CustomerID=("CustomerID", "first"),
        Country=("Country", "first"),
    )

    uk_revenue = float(sales_df.loc[sales_df["Country"] == "United Kingdom", "TotalPrice"].sum())
    monthly = (
        sales_df.groupby("YearMonth", as_index=False)
        .agg(
            Revenue=("TotalPrice", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("YearMonth")
    )
    full_months = monthly[monthly["YearMonth"] != "2011-12"]
    peak_month_row = full_months.loc[full_months["Revenue"].idxmax()]

    top_countries_non_uk = (
        sales_df[sales_df["Country"] != "United Kingdom"]
        .groupby("Country", as_index=False)["TotalPrice"]
        .sum()
        .sort_values("TotalPrice", ascending=False)
        .head(5)
    )

    top_products = (
        sales_df.groupby(["StockCode", "Description"], as_index=False)
        .agg(Revenue=("TotalPrice", "sum"), Units=("Quantity", "sum"))
        .sort_values("Revenue", ascending=False)
        .head(5)
    )

    cancel_orders = int(cancellations_df["InvoiceNo"].nunique())
    identified_orders = int(sales_df.loc[sales_df["CustomerID"].notna(), "InvoiceNo"].nunique())

    return {
        "total_revenue_gbp": round(total_revenue, 2),
        "total_orders": int(len(order_totals)),
        "avg_order_value_gbp": round(float(order_totals["OrderRevenue"].mean()), 2),
        "median_order_value_gbp": round(float(order_totals["OrderRevenue"].median()), 2),
        "avg_units_per_order": round(float(order_totals["OrderUnits"].mean()), 1),
        "uk_revenue_share_pct": round(100.0 * uk_revenue / total_revenue, 2),
        "peak_full_month": str(peak_month_row["YearMonth"]),
        "peak_month_revenue_gbp": round(float(peak_month_row["Revenue"]), 2),
        "identified_customer_cancel_rate_pct": round(
            100.0 * cancel_orders / max(identified_orders + cancel_orders, 1), 2
        ),
        "top_5_non_uk_markets": [
            {"country": r["Country"], "revenue_gbp": round(float(r["TotalPrice"]), 2)}
            for _, r in top_countries_non_uk.iterrows()
        ],
        "top_5_products": [
            {
                "stock_code": r["StockCode"],
                "description": r["Description"],
                "revenue_gbp": round(float(r["Revenue"]), 2),
            }
            for _, r in top_products.iterrows()
        ],
    }


def _plot_monthly_revenue_orders(sales_df: pd.DataFrame) -> None:
    monthly = (
        sales_df.groupby("YearMonth", as_index=False)
        .agg(
            Revenue=("TotalPrice", "sum"),
            Orders=("InvoiceNo", "nunique"),
            ActiveCustomers=("CustomerID", "nunique"),
        )
        .sort_values("YearMonth")
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    colors = [
        PALETTE["neutral"] if ym == "2011-12" else PALETTE["primary"]
        for ym in monthly["YearMonth"]
    ]
    bars = ax1.bar(monthly["YearMonth"], monthly["Revenue"] / 1e3, color=colors, alpha=0.9)
    ax1.set_ylabel("Monthly Revenue (£ Thousands)", fontweight="bold")
    ax1.set_title(
        "Monthly E-Commerce Revenue & Order Volume (Dec 2010 – Dec 2011*)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}k"))

    for bar, val in zip(bars, monthly["Revenue"] / 1e3):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 18,
            f"£{val:,.0f}k",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax1.annotate(
        "Q4 Peak (Nov 2011)",
        xy=("2011-11", monthly.loc[monthly["YearMonth"] == "2011-11", "Revenue"].iloc[0] / 1e3),
        xytext=("2011-08", 1320),
        arrowprops={"arrowstyle": "->", "color": PALETTE["accent"], "lw": 1.5},
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["accent"],
    )
    ax1.set_ylim(0, monthly["Revenue"].max() / 1e3 * 1.18)

    ax2.plot(
        monthly["YearMonth"],
        monthly["Orders"],
        marker="o",
        linewidth=2.3,
        color=PALETTE["secondary"],
        label="Completed Orders",
    )
    ax2.plot(
        monthly["YearMonth"],
        monthly["ActiveCustomers"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color=PALETTE["accent"],
        label="Active Identified Customers",
    )
    ax2.set_ylabel("Count", fontweight="bold")
    ax2.set_xlabel("Month (*2011-12 covers Dec 1–9 only)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True)
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_monthly_revenue_orders.png", dpi=160)
    plt.close(fig)


def _plot_seasonality_heatmap_hourly(sales_df: pd.DataFrame) -> None:
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    orders_unique = sales_df.drop_duplicates(subset=["InvoiceNo"])

    pivot = (
        orders_unique.pivot_table(
            index="DayOfWeek",
            columns="Hour",
            values="InvoiceNo",
            aggfunc="nunique",
            fill_value=0,
        )
        .reindex(day_order)
    )
    rev_by_day = (
        sales_df.groupby("DayOfWeek", as_index=False)["TotalPrice"]
        .sum()
        .set_index("DayOfWeek")
        .reindex(day_order)
        .fillna(0)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    sns.heatmap(
        pivot,
        cmap="YlGnBu",
        linewidths=0.3,
        ax=ax1,
        cbar_kws={"label": "Unique Orders"},
    )
    ax1.set_title("Order Density by Day of Week & Hour of Day", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Hour of Day (24h)", fontweight="bold")
    ax1.set_ylabel("")

    bars = ax2.barh(
        rev_by_day.index[::-1],
        rev_by_day["TotalPrice"].values[::-1] / 1e6,
        color=PALETTE["primary"],
        alpha=0.88,
    )
    ax2.set_title("Total Revenue by Day of Week", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Total Revenue (£ Millions)", fontweight="bold")
    ax2.xaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:.1f}M"))
    for bar, val in zip(bars, rev_by_day["TotalPrice"].values[::-1] / 1e6):
        ax2.text(
            val + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"£{val:.2f}M",
            va="center",
            fontsize=9,
        )
    ax2.set_xlim(0, rev_by_day["TotalPrice"].max() / 1e6 * 1.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_seasonality_heatmap_hourly.png", dpi=160)
    plt.close(fig)


def _plot_top_countries_products(sales_df: pd.DataFrame) -> None:
    top_countries = (
        sales_df[sales_df["Country"] != "United Kingdom"]
        .groupby("Country", as_index=False)["TotalPrice"]
        .sum()
        .sort_values("TotalPrice", ascending=False)
        .head(10)
    )
    top_products = (
        sales_df.groupby("Description", as_index=False)["TotalPrice"]
        .sum()
        .sort_values("TotalPrice", ascending=False)
        .head(10)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

    sns.barplot(
        data=top_countries,
        y="Country",
        x="TotalPrice",
        color=PALETTE["secondary"],
        ax=ax1,
    )
    ax1.set_title("Top 10 International Markets (Excluding UK)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Revenue (£)", fontweight="bold")
    ax1.set_ylabel("")
    ax1.xaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))

    top_products["ShortDesc"] = top_products["Description"].str.slice(0, 32)
    sns.barplot(
        data=top_products,
        y="ShortDesc",
        x="TotalPrice",
        color=PALETTE["primary"],
        ax=ax2,
    )
    ax2.set_title("Top 10 Merchandise Products by Revenue", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Revenue (£)", fontweight="bold")
    ax2.set_ylabel("")
    ax2.xaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_top_countries_products.png", dpi=160)
    plt.close(fig)


def _plot_cohort_retention(sales_df: pd.DataFrame) -> dict[str, float]:
    cust = sales_df.dropna(subset=["CustomerID"]).copy()
    cust["OrderMonth"] = cust["InvoiceDate"].dt.to_period("M")
    cust["CohortMonth"] = cust.groupby("CustomerID")["OrderMonth"].transform("min")
    cust["CohortIndex"] = (cust["OrderMonth"] - cust["CohortMonth"]).apply(lambda x: x.n)

    cohort_counts = (
        cust.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_sizes = cohort_counts.iloc[:, 0]
    retention = cohort_counts.divide(cohort_sizes, axis=0) * 100.0
    retention.index = retention.index.astype(str)

    # Exclude partial Dec 2011 row for cleaner retention visualization
    retention_plot = retention.loc[retention.index != "2011-12"]
    mask = retention_plot == 0

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(
        retention_plot,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        mask=mask,
        vmin=0,
        vmax=60,
        linewidths=0.4,
        cbar_kws={"label": "Retention Rate (%)"},
        ax=ax,
    )
    ax.set_title("Monthly Customer Acquisition Cohort Retention (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Months Since First Purchase", fontweight="bold")
    ax.set_ylabel("Acquisition Cohort", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_cohort_retention_heatmap.png", dpi=160)
    plt.close(fig)

    m1_retention = float(retention_plot[1].replace(0, np.nan).mean())
    m3_retention = float(retention_plot[3].replace(0, np.nan).mean())
    return {
        "avg_month_1_retention_pct": round(m1_retention, 2),
        "avg_month_3_retention_pct": round(m3_retention, 2),
    }


def run_eda(
    sales_df: pd.DataFrame, cancellations_df: pd.DataFrame
) -> dict[str, object]:
    """Generate all EDA plots and return consolidated business KPIs."""
    ensure_directories()
    kpis = compute_eda_kpis(sales_df, cancellations_df)
    _plot_monthly_revenue_orders(sales_df)
    _plot_seasonality_heatmap_hourly(sales_df)
    _plot_top_countries_products(sales_df)
    cohort_metrics = _plot_cohort_retention(sales_df)
    kpis.update(cohort_metrics)
    return kpis
