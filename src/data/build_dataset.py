"""End-to-end dataset build: raw -> cleaned -> features."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.cleaner import clean_pipeline
from src.data.loader import load_raw
from src.data.validator import validate_all
from src.features.build_features import build_customer_features
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_interim(out_path: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    if out_path is None:
        out_path = cfg["paths"]["interim_data"]
    raw = load_raw()
    validate_all(raw)
    cleaned = clean_pipeline(raw)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(out_path, index=False)
    logger.info("Saved interim to %s", out_path)
    return cleaned


def build_processed(out_path: str | None = None, cutoff=None) -> pd.DataFrame:
    cfg = load_config()
    if out_path is None:
        out_path = cfg["paths"]["processed_data"]
    interim_path = cfg["paths"]["interim_data"]
    if Path(interim_path).exists():
        cleaned = pd.read_parquet(interim_path)
    else:
        cleaned = build_interim()
    validate_all(cleaned)
    features = build_customer_features(cleaned, cutoff=cutoff, horizon_days=cfg["features"]["churn_horizon_days"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_path, index=False)
    logger.info("Saved processed features to %s (%d customers)", out_path, len(features))
    return features


if __name__ == "__main__":
    build_interim()
    build_processed()