"""Pydantic schemas for API requests/responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class CustomerFeatures(BaseModel):
    customer_id: Any | None = None
    recency: float
    frequency: float
    monetary_total: float
    monetary_avg_order: float = 0.0
    total_qty: float = 0.0
    n_lines: float = 0.0
    avg_basket_size: float = 0.0
    n_products: float = 0.0
    return_rate: float = 0.0
    gap_variance: float = 0.0
    freq_trend: float = 0.0
    seasonal_conc: float = 0.0
    discount_sensitivity: float = 0.0
    top_product_share: float = 0.0
    country: str = "United Kingdom"
    lifetime_days: float = 0.0
    engagement_score: float = 0.0


class PredictionResponse(BaseModel):
    customer_id: Any | None = None
    churn_probability: float
    churn_label: int
    segment: str | None = None
    clv_estimate: float | None = None
    explanation: dict[str, Any] | None = None


class BatchPredictionResponse(BaseModel):
    n_scored: int
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str = "ok"
    model: str = "random_forest"


class MetadataResponse(BaseModel):
    model_name: str
    features: list[str]
    metrics: dict[str, Any]