"""SHAP-based explainability for the production churn model."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.logging import get_logger

logger = get_logger(__name__)


def explain_global(artifacts_dir: str = "models_artifacts", out_dir: str = "docs") -> str:
    adir = Path(artifacts_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    # choose best model
    best = (adir / "best_classical.txt").read_text().strip() if (adir / "best_classical.txt").exists() else "xgboost"
    model = joblib.load(adir / f"{best}.joblib")
    # features
    X = pd.read_parquet(adir / "test_features.parquet")
    # ensure unscaled for tree models
    if best in ("logistic_regression", "knn"):
        from src.features.preprocess import prepare_features
        Xs = prepare_features(X, fit=False, artifacts_dir=str(adir))[0]
        Xuse = Xs
    else:
        from src.features.preprocess import get_unscaled_features
        Xuse = get_unscaled_features(X, artifacts_dir=str(adir))

    explainer = shap.TreeExplainer(model) if hasattr(model, "estimators_") or "xgb" in best or "forest" in best or "tree" in best or "lgb" in best else shap.Explainer(model, Xuse)
    try:
        shap_values = explainer.shap_values(Xuse)
    except Exception:
        shap_values = explainer(Xuse).values
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, Xuse, show=False)
    out_path = odir / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP summary to %s", out_path)

    # feature importance ranking
    imp = np.abs(shap_values).mean(axis=0)
    ranking = sorted(zip(Xuse.columns, imp), key=lambda x: -x[1])
    (adir / "shap_feature_ranking.json").write_text(__import__("json").dumps(ranking))
    return str(out_path)


def explain_individual(customer_idx: int = 0, artifacts_dir: str = "models_artifacts", out_dir: str = "docs") -> str:
    adir = Path(artifacts_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    best = (adir / "best_classical.txt").read_text().strip() if (adir / "best_classical.txt").exists() else "xgboost"
    model = joblib.load(adir / f"{best}.joblib")
    X = pd.read_parquet(adir / "test_features.parquet")
    if best in ("logistic_regression", "knn"):
        from src.features.preprocess import prepare_features
        Xuse = prepare_features(X, fit=False, artifacts_dir=str(adir))[0]
    else:
        from src.features.preprocess import get_unscaled_features
        Xuse = get_unscaled_features(X, artifacts_dir=str(adir))

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xuse)
    if isinstance(sv, list):
        sv = sv[1]

    i = customer_idx
    # Save a bar chart of top SHAP values (robust across shap versions)
    try:
        vals = np.array(sv[i]).ravel()
        idxs = np.argsort(np.abs(vals))[-12:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(idxs)), vals[idxs])
        ax.set_yticks(range(len(idxs)))
        ax.set_yticklabels([Xuse.columns[j] for j in idxs])
        ax.set_title(f"SHAP values (customer {i})")
        out_path = odir / f"shap_force_{i}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        return str(out_path)
    except Exception as e:
        logger.warning("shap individual failed: %s", e)
        return ""