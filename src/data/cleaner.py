"""Data cleaning logic for the Online Retail II dataset."""

from __future__ import annotations

import pandas as pd

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Administrative stock codes to exclude from product-level features.
ADMIN_CODES = {"POST", "D", "M", "BANK CHARGES", "PADS", "DOT", "CRUK"}


def remove_missing_customer_id(df: pd.DataFrame, customer_col: str = "Customer ID") -> pd.DataFrame:
    """Drop rows without a Customer ID (kept for product-level analysis separately)."""
    before = len(df)
    out = df[df[customer_col].notna()].copy()
    logger.info("Dropped %d rows missing Customer ID", before - len(out))
    return out


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate invoice lines."""
    before = len(df)
    out = df.drop_duplicates().copy()
    logger.info("Dropped %d exact duplicate rows", before - len(out))
    return out


def handle_returns(df: pd.DataFrame, qty_col: str = "Quantity") -> pd.DataFrame:
    """Flag returns (negative quantity) rather than dropping them.

    Adds ``is_return`` column.
    """
    out = df.copy()
    out["is_return"] = (out[qty_col] < 0).astype(int)
    return out


def clean_price(df: pd.DataFrame, price_col: str = "Price") -> pd.DataFrame:
    """Remove rows with non-positive price (adjustments/manual corrections)."""
    before = len(df)
    out = df[df[price_col] > 0].copy()
    logger.info("Dropped %d rows with non-positive price", before - len(out))
    return out


def filter_admin_codes(df: pd.DataFrame, stock_col: str = "StockCode") -> pd.DataFrame:
    """Remove administrative (non-product) stock codes."""
    before = len(df)
    codes = df[stock_col].astype(str).str.strip().str.upper()
    mask = ~codes.isin(ADMIN_CODES)
    out = df[mask].copy()
    logger.info("Dropped %d administrative-code rows", before - len(out))
    return out


def standardize_descriptions(df: pd.DataFrame, stock_col: str = "StockCode",
                            desc_col: str = "Description") -> pd.DataFrame:
    """Standardise descriptions via a lookup table keyed on StockCode."""
    out = df.copy()
    # Build lookup: most common description per stock code
    lookup = (
        out.groupby(stock_col)[desc_col]
        .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None)
    )
    out[desc_col] = out[stock_col].map(lookup).fillna(out[desc_col])
    out[desc_col] = out[desc_col].astype(str).str.strip().str.upper()
    return out


def handle_outliers_iqr(df: pd.DataFrame, col: str, multiplier: float = 1.5) -> pd.DataFrame:
    """Flag outlier rows based on IQR bounds (does not drop; adds flag column)."""
    out = df.copy()
    q1 = out[col].quantile(0.25)
    q3 = out[col].quantile(0.75)
    iqr = q3 - q1
    lo = q1 - multiplier * iqr
    hi = q3 + multiplier * iqr
    out[f"{col}_outlier"] = ((out[col] < lo) | (out[col] > hi)).astype(int)
    return out


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline for customer-level modeling."""
    cfg = load_config()
    c = cfg["cleaning"]
    out = df.copy()
    out = standardize_types_df(out, cfg)
    out = remove_missing_customer_id(out, cfg["data"]["customer_id_col"])
    out = deduplicate(out)
    out = handle_returns(out, cfg["data"]["qty_col"])
    out = clean_price(out, cfg["data"]["price_col"])
    out = filter_admin_codes(out, cfg["data"]["stock_col"])
    out = standardize_descriptions(out, cfg["data"]["stock_col"], cfg["data"]["desc_col"])
    # outlier flags
    out = handle_outliers_iqr(out, cfg["data"]["qty_col"], c["iqr_multiplier"])
    out = handle_outliers_iqr(out, cfg["data"]["price_col"], c["iqr_multiplier"])
    out = out.sort_values(cfg["data"]["date_col"]).reset_index(drop=True)
    logger.info("Cleaned table: %d rows", len(out))
    return out


def standardize_types_df(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from src.data.loader import standardize_types
    return standardize_types(df, cfg)