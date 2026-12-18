"""Central configuration for paths, constants, and modeling parameters."""

from pathlib import Path

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_XLSX_PATH = DATA_RAW_DIR / "online_retail.xlsx"
RAW_CSV_PATH = DATA_RAW_DIR / "online_retail_raw.csv"
CLEAN_SALES_PATH = DATA_PROCESSED_DIR / "clean_transactions.csv"
CANCELLATIONS_PATH = DATA_PROCESSED_DIR / "cancellations.csv"
RFM_SEGMENTS_PATH = DATA_PROCESSED_DIR / "rfm_segments.csv"
CHURN_FEATURES_PATH = DATA_PROCESSED_DIR / "churn_features.csv"
METRICS_SUMMARY_PATH = REPORTS_DIR / "metrics_summary.json"

# Non-merchandise administrative/service StockCodes in UCI Online Retail
NON_MERCHANDISE_CODES = {
    "POST",
    "DOT",
    "M",
    "C2",
    "D",
    "S",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "PADS",
    "B",
}

# Temporal cutoff for 90-day customer churn prediction
# Dataset spans 2010-12-01 to 2011-12-09
CHURN_CUTOFF_DATE = "2011-09-10"

# Temporal cutoff for daily revenue forecasting holdout (~8 weeks)
FORECAST_CUTOFF_DATE = "2011-10-15"

RANDOM_STATE = 42

# Plot styling palette
PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#2e8b57",
    "accent": "#d95f02",
    "danger": "#c0392b",
    "neutral": "#5d6d7e",
    "light": "#d6eaf8",
}


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for path in (DATA_RAW_DIR, DATA_PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
