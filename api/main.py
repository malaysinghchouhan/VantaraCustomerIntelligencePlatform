"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from api.routers.meta import router as meta_router
from api.routers.predict import router as predict_router

app = FastAPI(title="Customer Behavior Prediction API", version="1.0.0")
app.include_router(predict_router)
app.include_router(meta_router)