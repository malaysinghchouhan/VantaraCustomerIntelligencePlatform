"""LIME example for a single prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.utils.logging import get_logger

logger = get_logger(__name__)


def lime_example(artifacts_dir: str = "models_artifacts", out_dir: str = "docs", idx: int = 0) -> str:
    adir = Path(artifacts_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    best = (adir / "best_classical.txt").read_text().strip() if (adir / "best_classical.txt").exists() else "random_forest"
    model = joblib.load(adir / f"{best}.joblib")
    X = pd.read_parquet(adir / "test_features.parquet")
    if best in ("logistic_regression", "knn"):
        from src.features.preprocess import prepare_features
        Xuse = prepare_features(X, fit=False, artifacts_dir=str(adir))[0]
    else:
        from src.features.preprocess import get_unscaled_features
        Xuse = get_unscaled_features(X, artifacts_dir=str(adir))

    explainer = LimeTabularExplainer(
        Xuse.values, feature_names=list(Xuse.columns), class_names=["not_churn", "churn"], mode="classification"
    )
    exp = explainer.explain_instance(Xuse.values[idx], model.predict_proba, num_features=10)
    html = exp.as_html()
    out_path = odir / "lime_example.html"
    out_path.write_text(html)
    logger.info("Saved LIME example to %s", out_path)
    return str(out_path)