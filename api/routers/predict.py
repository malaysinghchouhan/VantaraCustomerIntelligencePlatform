"""Prediction endpoints."""

from __future__ import annotations

from io import StringIO

import pandas as pd
from fastapi import APIRouter, File, UploadFile

from api.schemas.customer import (
    BatchPredictionResponse,
    CustomerFeatures,
    PredictionResponse,
)
from api.services import score_customers

router = APIRouter(prefix="/predict", tags=["prediction"])


@router.post("/customer", response_model=PredictionResponse)
def predict_customer(customer: CustomerFeatures) -> PredictionResponse:
    rec = customer.model_dump()
    res = score_customers([rec])[0]
    return PredictionResponse(**res)


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(file: UploadFile = File(...)) -> BatchPredictionResponse:
    content = await file.read()
    text = content.decode("utf-8")
    df = pd.read_csv(StringIO(text))
    records = df.to_dict(orient="records")
    results = score_customers(records)
    return BatchPredictionResponse(n_scored=len(results), results=[PredictionResponse(**r) for r in results])