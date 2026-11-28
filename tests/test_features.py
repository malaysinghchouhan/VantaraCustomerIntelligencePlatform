"""Unit tests for feature engineering."""

from __future__ import annotations

import pandas as pd

from src.features.build_features import build_customer_features, determine_cutoff


def _sample_df():
    return pd.DataFrame({
        "Customer ID": [1, 1, 2, 2],
        "Invoice": ["A", "B", "C", "D"],
        "StockCode": ["X", "Y", "X", "Z"],
        "Description": ["d", "d", "d", "d"],
        "Quantity": [1, 2, 1, 3],
        "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-06-01", "2010-02-01", "2010-07-01"]),
        "Price": [10.0, 5.0, 10.0, 7.0],
        "Country": ["UK", "UK", "UK", "UK"],
    })


def test_build_features_no_leakage():
    df = _sample_df()
    cutoff = pd.Timestamp("2010-06-15")
    feats = build_customer_features(df, cutoff=cutoff, horizon_days=90)
    # customer 1: no future purchase -> churn
    c1 = feats[feats["Customer ID"] == 1].iloc[0]
    assert c1["churn"] == 1
    # customer 2: future purchase 2010-07 -> within horizon -> not churn
    c2 = feats[feats["Customer ID"] == 2].iloc[0]
    assert c2["churn"] == 0


def test_recency_uses_only_past():
    df = _sample_df()
    cutoff = pd.Timestamp("2010-03-01")
    feats = build_customer_features(df, cutoff=cutoff, horizon_days=90)
    c1 = feats[feats["Customer ID"] == 1].iloc[0]
    # last past purchase 2010-01-01 -> recency ~59 days
    assert c1["recency"] >= 50


def test_determine_cutoff():
    df = _sample_df()
    c = determine_cutoff(df, "InvoiceDate", 90)
    assert c < df["InvoiceDate"].max()