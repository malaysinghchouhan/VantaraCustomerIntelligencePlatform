"""Metadata and health endpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    p = ROOT / "models_artifacts" / "classical_results.json"
    if p.exists():
        metrics = json.loads(p.read_text())
    return MetadataResponse(model_name=art["best_name"], features=art["feature_cols"], metrics=metrics)