"""API integration tests."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app


def _sample_record():
    df = pd.read_parquet("data/processed/customer_features.parquet")
    row = df.iloc[0].to_dict()
    return row


def test_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metadata():
    client = TestClient(app)
    r = client.get("/metadata")
    assert r.status_code == 200
    assert "features" in r.json()


def test_predict_customer():
    client = TestClient(app)
    rec = _sample_record()
    # remove target fields not in schema? keep features
    r = client.post("/predict/customer", json=rec)
    assert r.status_code == 200
    body = r.json()
    assert "churn_probability" in body
    assert 0 <= body["churn_probability"] <= 1