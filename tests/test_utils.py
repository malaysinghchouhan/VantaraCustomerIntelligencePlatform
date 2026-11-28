"""Tests for utilities and preprocessing."""

from __future__ import annotations

import pandas as pd
from src.utils.config import load_config
from src.utils.logging import get_logger


def test_config_load():
    cfg = load_config()
    assert "paths" in cfg


def test_logger():
    log = get_logger("test")
    assert log is not None


def test_metrics():
    from src.models.metrics import classification_metrics, regression_metrics
    cm = classification_metrics([0, 1, 1], [0, 1, 0], [0.1, 0.9, 0.4])
    assert "roc_auc" in cm
    rm = regression_metrics([1.0, 2.0], [1.1, 1.9])
    assert "r2" in rm


import tempfile, os
def test_preprocess():
    from src.features.preprocess import prepare_features, get_unscaled_features
    df = pd.read_parquet("data/processed/customer_features.parquet").head(5)
    d = tempfile.mkdtemp()
    prepare_features(df, fit=True, artifacts_dir=d)
    Xs, _ = prepare_features(df, fit=False, artifacts_dir=d)
    assert Xs.shape[0] == 5
    Xu = get_unscaled_features(df, artifacts_dir=d)
    assert Xu.shape[0] == 5


def test_plain_language():
    from src.explainability.plain_language import explain_customer
    s = explain_customer(1, 0.8, ["recency", "frequency"])
    assert "high" in s