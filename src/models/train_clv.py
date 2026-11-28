"""Train CLV regression model (predict future revenue)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.features.preprocess import get_unscaled_features, prepare_features
from src.models.metrics import regression_metrics
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None


def train_clv(seed: int = 42, artifacts_dir: str = "models_artifacts") -> dict:
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg["paths"]["processed_data"])
    y = df["future_revenue"].values
    prepare_features(df, fit=True, artifacts_dir=adir)
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=seed)

    Xtr = get_unscaled_features(X_train, artifacts_dir=adir)
    Xte = get_unscaled_features(X_test, artifacts_dir=adir)

    models = {}
    models["rf_clv"] = RandomForestRegressor(n_estimators=500, max_depth=10, random_state=seed, n_jobs=-1)
    if XGBRegressor is not None:
        models["xgb_clv"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                         random_state=seed, n_jobs=-1, tree_method="hist")

    results = {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xtr, y_train)
        pred = m.predict(Xte)
        mets = regression_metrics(y_test, pred)
        results[name] = {"metrics": mets, "time": time.time() - t0}
        joblib.dump(m, adir / f"{name}.joblib")
        logger.info("%s: R2=%.4f RMSE=%.4f", name, mets["r2"], mets["rmse"])

    best = max(results, key=lambda n: results[n]["metrics"]["r2"])
    (adir / "best_clv.txt").write_text(best)
    (adir / "clv_results.json").write_text(json.dumps(results, indent=2, default=str))
    return results