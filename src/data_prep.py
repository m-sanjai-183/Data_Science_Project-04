"""Data loading, quality auditing, cleaning, and feature extraction."""

from __future__ import annotations

import pandas as pd

from .config import (
    CANCELLATIONS_PATH,
    CLEAN_SALES_PATH,
    NON_MERCHANDISE_CODES,
    RAW_CSV_PATH,
    RAW_XLSX_PATH,
    ensure_directories,
)


def load_raw_data(use_csv_cache: bool = True) -> pd.DataFrame:
    """Load the raw UCI Online Retail dataset, caching a fast CSV copy."""
    ensure_directories()
    if use_csv_cache and RAW_CSV_PATH.exists():
        df = pd.read_csv(
            RAW_CSV_PATH,
            dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
            parse_dates=["InvoiceDate"],
        )
        return df

    if not RAW_XLSX_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_XLSX_PATH}. "
            "Download it from UCI ML Repository (ID 352)."
        )

    df = pd.read_excel(RAW_XLSX_PATH)
    for col in ("InvoiceNo", "StockCode", "Description", "Country"):
        df[col] = df[col].astype("string")
    df.to_csv(RAW_CSV_PATH, index=False)
    return df


def audit_data_quality(df: pd.DataFrame) -> dict[str, int | float | str]:
    """Compute data quality statistics on the raw transactional dataset."""
    invoice_str = df["InvoiceNo"].astype(str)
    stock_str = df["StockCode"].astype(str).str.strip().str.upper()

    return {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_customer_id": int(df["CustomerID"].isna().sum()),
        "missing_description": int(df["Description"].isna().sum()),
        "cancellation_rows": int(invoice_str.str.startswith("C").sum()),
        "non_positive_qty_rows": int((df["Quantity"] <= 0).sum()),
        "non_positive_price_rows": int((df["UnitPrice"] <= 0).sum()),
        "non_merchandise_rows": int(stock_str.isin(NON_MERCHANDISE_CODES).sum()),
        "date_start": str(df["InvoiceDate"].min()),
        "date_end": str(df["InvoiceDate"].max()),
        "unique_countries_raw": int(df["Country"].nunique()),
    }


def _add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append derived revenue and calendar columns to a transaction DataFrame."""
    out = df.copy()
    out["TotalPrice"] = out["Quantity"] * out["UnitPrice"]
    out["InvoiceDateOnly"] = out["InvoiceDate"].dt.floor("D")
    out["YearMonth"] = out["InvoiceDate"].dt.to_period("M").astype(str)
    out["DayOfWeek"] = out["InvoiceDate"].dt.day_name()
    out["DayOfWeekNum"] = out["InvoiceDate"].dt.dayofweek
    out["Hour"] = out["InvoiceDate"].dt.hour
    return out


def clean_transactions(
    df: pd.DataFrame, save_outputs: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | float | str]]:
    """Clean raw transactions into completed merchandise sales and cancellations.

    Returns
    -------
    sales_df : Completed positive merchandise line items (both guest & identified).
    cancellations_df : Cancelled invoice line items with valid CustomerID.
    audit_stats : Dictionary combining raw audit and post-cleaning summary counts.
    """
    ensure_directories()
    audit_stats = audit_data_quality(df)

    dedup = df.drop_duplicates().copy()
    dedup["InvoiceNo"] = dedup["InvoiceNo"].astype(str).str.strip()
    dedup["StockCode"] = dedup["StockCode"].astype(str).str.strip()
    dedup["Description"] = dedup["Description"].fillna("UNKNOWN").astype(str).str.strip()
    dedup["Country"] = dedup["Country"].astype(str).str.strip()

    is_cancel = dedup["InvoiceNo"].str.startswith("C")
    is_merch = ~dedup["StockCode"].str.upper().isin(NON_MERCHANDISE_CODES)

    sales_mask = (
        (~is_cancel)
        & is_merch
        & (dedup["Quantity"] > 0)
        & (dedup["UnitPrice"] > 0)
    )
    sales_df = _add_calendar_columns(dedup.loc[sales_mask])
    sales_df["CustomerID"] = sales_df["CustomerID"].astype("Int64")

    cancel_mask = is_cancel & is_merch & dedup["CustomerID"].notna()
    cancellations_df = _add_calendar_columns(dedup.loc[cancel_mask])
    cancellations_df["CustomerID"] = cancellations_df["CustomerID"].astype("Int64")

    audit_stats["clean_sales_rows"] = int(len(sales_df))
    audit_stats["clean_identified_sales_rows"] = int(sales_df["CustomerID"].notna().sum())
    audit_stats["clean_guest_sales_rows"] = int(sales_df["CustomerID"].isna().sum())
    audit_stats["clean_cancellations_rows"] = int(len(cancellations_df))
    audit_stats["total_clean_revenue_gbp"] = round(float(sales_df["TotalPrice"].sum()), 2)
    audit_stats["unique_customers_clean"] = int(sales_df["CustomerID"].dropna().nunique())
    audit_stats["unique_invoices_clean"] = int(sales_df["InvoiceNo"].nunique())
    audit_stats["unique_products_clean"] = int(sales_df["StockCode"].nunique())

    if save_outputs:
        sales_df.to_csv(CLEAN_SALES_PATH, index=False)
        cancellations_df.to_csv(CANCELLATIONS_PATH, index=False)

    return sales_df, cancellations_df, audit_stats
