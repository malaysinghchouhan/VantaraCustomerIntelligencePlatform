"""Preprocessing: encoding, scaling, artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

CATEGORICAL_LOW = ["country"]
NUMERIC_FEATURES = [
    "recency", "frequency", "monetary_total", "monetary_avg_order", "total_qty",
    "n_lines", "avg_basket_size", "n_products", "return_rate", "gap_variance",
    "freq_trend", "seasonal_conc", "discount_sensitivity", "top_product_share",
    "lifetime_days", "engagement_score",
]
TARGET_CHURN = "churn"
TARGET_CLV = "future_revenue"


def prepare_features(df: pd.DataFrame, fit: bool = True, artifacts_dir: str = "models_artifacts") -> tuple[pd.DataFrame, dict]:
    """Encode categoricals and scale numerics.

    Returns (X dataframe with model-ready columns, artifacts dict).
    """
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    # one-hot country
    country_dummies = pd.get_dummies(work["country"].astype(str), prefix="country")
    # align columns on fit/transform
    if fit:
        country_cols = list(country_dummies.columns)
        joblib.dump(country_cols, adir / "country_columns.joblib")
    else:
        country_cols = joblib.load(adir / "country_columns.joblib")
        # reindex
        country_dummies = country_dummies.reindex(columns=country_cols, fill_value=0)

    work = pd.concat([work.drop(columns=["country"]), country_dummies], axis=1)

    feature_cols = NUMERIC_FEATURES + [c for c in country_dummies.columns]
    X = work[feature_cols].copy()

    # scaling
    scaler_path = adir / "scaler.joblib"
    if fit:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
        joblib.dump(scaler, scaler_path)
        joblib.dump(feature_cols, adir / "feature_columns.joblib")
    else:
        scaler = joblib.load(scaler_path)
        feature_cols = joblib.load(adir / "feature_columns.joblib")
        X = X.reindex(columns=feature_cols, fill_value=0)
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)

    artifacts = {"feature_cols": feature_cols, "scaler_path": str(scaler_path)}
    # persist feature list
    (adir / "feature_columns.json").write_text(json.dumps(feature_cols, indent=2))
    return X_scaled, artifacts


def get_unscaled_features(df: pd.DataFrame, artifacts_dir: str = "models_artifacts") -> pd.DataFrame:
    """Return unscaled feature matrix (for tree models)."""
    work = df.copy()
    country_dummies = pd.get_dummies(work["country"].astype(str), prefix="country")
    adir = Path(artifacts_dir)
    if (adir / "country_columns.joblib").exists():
        country_cols = joblib.load(adir / "country_columns.joblib")
        country_dummies = country_dummies.reindex(columns=country_cols, fill_value=0)
    work = pd.concat([work.drop(columns=["country"]), country_dummies], axis=1)
    feature_cols = joblib.load(adir / "feature_columns.joblib") if (adir / "feature_columns.joblib").exists() else (NUMERIC_FEATURES + list(country_dummies.columns))
    X = work.reindex(columns=feature_cols, fill_value=0)
    return X