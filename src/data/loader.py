"""Load raw transaction data from the source workbook."""

from __future__ import annotations

import pandas as pd

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_raw(path: str | None = None, sheets: list[str] | None = None) -> pd.DataFrame:
    """Load both sheets of the Online Retail II workbook and concatenate.

    Parameters
    ----------
    path : str, optional
        Path to the ``.xlsx`` workbook. Defaults to config value.
    sheets : list of str, optional
        Sheet names to load. Defaults to config value.
    """
    cfg = load_config()
    if path is None:
        path = cfg["paths"]["raw_data"]
    if sheets is None:
        sheets = cfg["data"]["sheets"]

    logger.info("Loading raw data from %s (sheets=%s)", path, sheets)
    frames: list[pd.DataFrame] = []
    for sh in sheets:
        df = pd.read_excel(path, sheet_name=sh)
        frames.append(df)
        logger.info("Loaded sheet '%s': %d rows", sh, len(df))

    combined = pd.concat(frames, ignore_index=True)
    # standardise column names (strip whitespace)
    combined.columns = [str(c).strip() for c in combined.columns]
    combined = combined.sort_values("InvoiceDate").reset_index(drop=True)
    logger.info("Combined raw table: %d rows, %d cols", *combined.shape)
    return combined


def standardize_types(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Standardise column dtypes."""
    if cfg is None:
        cfg = load_config()
    d = cfg["data"]
    out = df.copy()
    out[d["customer_id_col"]] = pd.to_numeric(out[d["customer_id_col"]], errors="coerce")
    out[d["date_col"]] = pd.to_datetime(out[d["date_col"]], errors="coerce")
    out[d["qty_col"]] = pd.to_numeric(out[d["qty_col"]], errors="coerce")
    out[d["price_col"]] = pd.to_numeric(out[d["price_col"]], errors="coerce")
    out[d["invoice_col"]] = out[d["invoice_col"]].astype(str)
    out[d["stock_col"]] = out[d["stock_col"]].astype(str)
    return out