"""Model loading and scoring helpers for the API."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.features.preprocess import get_unscaled_features

ARTIFACTS = ROOT / "models_artifacts"


def load_artifacts() -> dict[str, Any]:
    best = (ARTIFACTS / "best_classical.txt").read_text().strip() if (ARTIFACTS / "best_classical.txt").exists() else "random_forest"
    model = joblib.load(ARTIFACTS / f"{best}.joblib")
    clv_model = None
    if (ARTIFACTS / "best_clv.txt").exists():
        clv_name = (ARTIFACTS / "best_clv.txt").read_text().strip()
        clv_model = joblib.load(ARTIFACTS / f"{clv_name}.joblib")
    seg_map = {}
    if (ARTIFACTS / "segment_name_map.json").exists():
        seg_map = json.loads((ARTIFACTS / "segment_name_map.json").read_text())
    # kmeans for segment assignment
    kmeans = joblib.load(ARTIFACTS / "kmeans.joblib") if (ARTIFACTS / "kmeans.joblib").exists() else None
    feature_cols = joblib.load(ARTIFACTS / "feature_columns.joblib")
    return {
        "best_name": best,
        "model": model,
        "clv_model": clv_model,
        "kmeans": kmeans,
        "segment_map": seg_map,
        "feature_cols": feature_cols,
    }


_ART = None


def get_artifacts() -> dict[str, Any]:
    global _ART
    if _ART is None:
        _ART = load_artifacts()
    return _ART


def _to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records)


def score_customers(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    art = get_artifacts()
    df = _to_frame(records)
    # ensure country column
    if "country" not in df.columns:
        df["country"] = "United Kingdom"
    # build feature rows in model space: use prepare_features transform
    # We need full feature df with all columns; fill missing with 0
    # Use the same preprocessing: construct a minimal customer features frame
    # For API, records are already engineered features. Transform via get_unscaled? 
    # We'll create a df with required columns and transform.
    from src.features.preprocess import NUMERIC_FEATURES
    for c in NUMERIC_FEATURES:
        if c not in df.columns:
            df[c] = 0.0
    # country one-hot via prepare_features requires a 'country' col and full df; transform
    X = get_unscaled_features(df, artifacts_dir=str(ARTIFACTS))
    # align
    X = X.reindex(columns=art["feature_cols"], fill_value=0)

    model = art["model"]
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)

    # CLV
    clv_est = None
    if art["clv_model"] is not None:
        clv_est = art["clv_model"].predict(X)

    # segment
    seg_labels = None
    if art["kmeans"] is not None:
        # scale using saved scaler
        from src.features.preprocess import prepare_features
        Xs = prepare_features(df, fit=False, artifacts_dir=str(ARTIFACTS))[0]
        Xs = Xs.reindex(columns=art["feature_cols"], fill_value=0)
        seg_ids = art["kmeans"].predict(Xs)
        seg_labels = [art["segment_map"].get(str(i), art["segment_map"].get(i, f"Segment {i}")) for i in seg_ids]

    results = []
    for i, r in enumerate(records):
        results.append({
            "customer_id": r.get("customer_id"),
            "churn_probability": float(proba[i]),
            "churn_label": int(preds[i]),
            "segment": seg_labels[i] if seg_labels is not None else None,
            "clv_estimate": float(clv_est[i]) if clv_est is not None else None,
        })
    return results