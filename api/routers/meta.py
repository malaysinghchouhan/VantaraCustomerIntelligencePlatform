"""Metadata and health endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from api.schemas.customer import HealthResponse, MetadataResponse
from api.services import get_artifacts

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    art = get_artifacts()
    return HealthResponse(status="ok", model=art["best_name"])


@router.get("/metadata", response_model=MetadataResponse)
def metadata() -> MetadataResponse:
    art = get_artifacts()
    metrics = {}
    p = Path("models_artifacts/classical_results.json")
    if p.exists():
        metrics = json.loads(p.read_text())
    return MetadataResponse(model_name=art["best_name"], features=art["feature_cols"], metrics=metrics)