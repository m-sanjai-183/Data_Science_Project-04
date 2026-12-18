"""RFM customer segmentation and K-Means clustering analysis."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import FIGURES_DIR, PALETTE, RANDOM_STATE, RFM_SEGMENTS_PATH, ensure_directories

sns.set_theme(style="whitegrid", context="notebook")


def compute_rfm_table(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate identified transactions into customer-level RFM metrics."""
    cust = sales_df.dropna(subset=["CustomerID"]).copy()
    snapshot_date = cust["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        cust.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            FirstPurchase=("InvoiceDate", "min"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
            TotalUnits=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
            Country=("Country", "first"),
        )
    )
    rfm["Recency"] = (snapshot_date - rfm["LastPurchase"]).dt.days
    rfm["TenureDays"] = (rfm["LastPurchase"] - rfm["FirstPurchase"]).dt.days + 1
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"]

    # Quartile scores (4 = best)
    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["Segment"] = rfm.apply(_assign_rfm_segment, axis=1)
    return rfm


def _assign_rfm_segment(row: pd.Series) -> str:
    """Map RFM quartile scores to actionable retail customer segments."""
    r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]
    if r >= 3 and f >= 3 and m >= 3:
        return "Champions"
    if f >= 3 and m >= 2:
        return "Loyal Customers"
    if r >= 3 and (f <= 2):
        return "Recent / Potential"
    if r == 2:
        return "At Risk"
    return "Hibernating / Lost"


def fit_kmeans_rfm(rfm: pd.DataFrame, k_min: int = 2, k_max: int = 8) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run K-Means on log1p-transformed standardized RFM features and select optimal k."""
    ensure_directories()
    features = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].values)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    ks = list(range(k_min, k_max + 1))
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels)))

    # Choose k=4 if silhouette is strong, or argmax silhouette in [3, 4, 5]
    candidate_ks = [k for k in ks if 3 <= k <= 5]
    best_k = max(candidate_ks, key=lambda k: silhouettes[ks.index(k)])
    best_sil = silhouettes[ks.index(best_k)]

    final_km = KMeans(n_clusters=best_k, n_init=25, random_state=RANDOM_STATE)
    rfm_out = rfm.copy()
    raw_clusters = final_km.fit_predict(X_scaled)

    # Order clusters from lowest to highest average Monetary for interpretability
    cluster_monetary = (
        pd.Series(rfm_out["Monetary"].values).groupby(raw_clusters).mean().sort_values()
    )
    cluster_map = {old: new for new, old in enumerate(cluster_monetary.index)}
    rfm_out["Cluster"] = pd.Series(raw_clusters).map(cluster_map).values

    cluster_labels = {
        0: "Low-Value / Lapsed",
        1: "Occasional Buyers",
        2: "Growing Regulars",
        3: "High-Value VIPs",
        4: "Ultra-VIP Wholesalers",
    }
    rfm_out["ClusterLabel"] = rfm_out["Cluster"].map(
        lambda c: cluster_labels.get(c, f"Cluster {c}")
    )

    _plot_cluster_selection(ks, inertias, silhouettes, best_k)
    _plot_rfm_overview(rfm_out)
    rfm_out.to_csv(RFM_SEGMENTS_PATH, index=False)

    seg_summary = (
        rfm_out.groupby("Segment", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            TotalRevenue=("Monetary", "sum"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
        )
        .sort_values("TotalRevenue", ascending=False)
    )
    total_rev = float(rfm_out["Monetary"].sum())
    seg_summary["RevenueSharePct"] = 100.0 * seg_summary["TotalRevenue"] / total_rev

    summary = {
        "total_rfm_customers": int(len(rfm_out)),
        "optimal_k": int(best_k),
        "best_silhouette_score": round(best_sil, 4),
        "segment_breakdown": [
            {
                "segment": r["Segment"],
                "customers": int(r["Customers"]),
                "revenue_gbp": round(float(r["TotalRevenue"]), 2),
                "revenue_share_pct": round(float(r["RevenueSharePct"]), 2),
                "avg_recency_days": round(float(r["AvgRecency"]), 1),
                "avg_frequency": round(float(r["AvgFrequency"]), 2),
                "avg_monetary_gbp": round(float(r["AvgMonetary"]), 2),
            }
            for _, r in seg_summary.iterrows()
        ],
    }
    return rfm_out, summary


def _plot_cluster_selection(
    ks: list[int], inertias: list[float], silhouettes: list[float], best_k: int
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(ks, inertias, marker="o", linewidth=2.2, color=PALETTE["primary"])
    ax1.axvline(best_k, linestyle="--", color=PALETTE["accent"], label=f"Selected k={best_k}")
    ax1.set_title("K-Means Elbow Curve (Log-RFM Features)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)", fontweight="bold")
    ax1.set_ylabel("Inertia (Within-Cluster SSE)", fontweight="bold")
    ax1.legend()

    ax2.plot(ks, silhouettes, marker="s", linewidth=2.2, color=PALETTE["secondary"])
    ax2.axvline(best_k, linestyle="--", color=PALETTE["accent"], label=f"Selected k={best_k}")
    ax2.set_title("Silhouette Score by Cluster Count", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)", fontweight="bold")
    ax2.set_ylabel("Silhouette Score", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_rfm_cluster_selection.png", dpi=160)
    plt.close(fig)


def _plot_rfm_overview(rfm_df: pd.DataFrame) -> None:
    seg_stats = (
        rfm_df.groupby("Segment", as_index=False)
        .agg(Customers=("CustomerID", "count"), Revenue=("Monetary", "sum"))
        .sort_values("Revenue", ascending=True)
    )
    total_rev = float(seg_stats["Revenue"].sum())
    total_cust = int(seg_stats["Customers"].sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    y = np.arange(len(seg_stats))
    h = 0.36
    ax1.barh(
        y + h / 2,
        100.0 * seg_stats["Revenue"] / total_rev,
        height=h,
        color=PALETTE["primary"],
        label="Revenue Share (%)",
    )
    ax1.barh(
        y - h / 2,
        100.0 * seg_stats["Customers"] / total_cust,
        height=h,
        color=PALETTE["accent"],
        alpha=0.85,
        label="Customer Share (%)",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(seg_stats["Segment"])
    ax1.set_xlabel("Share of Total (%)", fontweight="bold")
    ax1.set_title("RFM Segments: Customer Share vs. Revenue Share", fontsize=12, fontweight="bold")
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.legend(loc="lower right")

    scatter_df = rfm_df.copy()
    scatter_df["LogMonetary"] = np.log10(scatter_df["Monetary"].clip(lower=1))
    scatter_df["LogFrequency"] = np.log10(scatter_df["Frequency"].clip(lower=1))

    sns.scatterplot(
        data=scatter_df,
        x="Recency",
        y="LogMonetary",
        hue="ClusterLabel",
        palette="viridis",
        alpha=0.65,
        s=28,
        ax=ax2,
    )
    ax2.set_title("K-Means RFM Clusters (Recency vs. Log10 Spend)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recency (Days Since Last Purchase)", fontweight="bold")
    ax2.set_ylabel("Log10 Total Spend (£)", fontweight="bold")
    ax2.legend(title="K-Means Cluster", fontsize=8.5, title_fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_rfm_segments_overview.png", dpi=160)
    plt.close(fig)


def run_rfm_analysis(sales_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Execute full RFM scoring and K-Means clustering pipeline."""
    rfm = compute_rfm_table(sales_df)
    return fit_kmeans_rfm(rfm)
