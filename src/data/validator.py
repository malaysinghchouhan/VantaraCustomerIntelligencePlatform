"""Automated data validation checks."""

from __future__ import annotations

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ValidationError(Exception):
    """Raised when a data validation check fails."""


REQUIRED_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    required = required or REQUIRED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValidationError(f"Missing required columns: {missing}")


def validate_null_rates(df: pd.DataFrame, thresholds: dict[str, float] | None = None) -> None:
    thresholds = thresholds or {"Invoice": 0.0, "StockCode": 0.0, "Quantity": 0.0,
                                "InvoiceDate": 0.0, "Price": 0.0, "Country": 0.0}
    for col, thr in thresholds.items():
        if col not in df.columns:
            continue
        rate = df[col].isna().mean()
        if rate > thr:
            raise ValidationError(f"Null rate for '{col}' = {rate:.4f} exceeds threshold {thr}")


def validate_date_range(df: pd.DataFrame, col: str = "InvoiceDate",
                        min_date: str | None = None, max_date: str | None = None) -> None:
    if col not in df.columns:
        return
    s = pd.to_datetime(df[col], errors="coerce")
    if min_date is not None and s.min() < pd.Timestamp(min_date):
        raise ValidationError(f"Date below min: {s.min()} < {min_date}")
    if max_date is not None and s.max() > pd.Timestamp(max_date):
        raise ValidationError(f"Date above max: {s.max()} > {max_date}")


def validate_all(df: pd.DataFrame) -> None:
    validate_schema(df)
    validate_null_rates(df)
    validate_date_range(df, min_date="2009-01-01", max_date="2012-01-01")
    logger.info("Data validation passed: %d rows", len(df))