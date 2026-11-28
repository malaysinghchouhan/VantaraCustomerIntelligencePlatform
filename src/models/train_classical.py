"""Train classical ML models for churn classification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.features.preprocess import (
    get_unscaled_features,
    prepare_features,
)
from src.models.metrics import classification_metrics
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None


def load_data():
    cfg = load_config()
    path = cfg["paths"]["processed_data"]
    df = pd.read_parquet(path)
    return df


def split_data(df, test_size=0.15, val_size=0.15, seed=42):
    y = df["churn"].values
    idx = np.arange(len(df))
    X_trainval, X_test, y_trainval, y_test, idx_tv, idx_test = train_test_split(
        df, y, idx, test_size=test_size, stratify=y, random_state=seed
    )
    # val from trainval
    val_rel = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val, idx_tr, idx_val = train_test_split(
        X_trainval, y_trainval, idx_tv, test_size=val_rel, stratify=y_trainval, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_all(seed: int = 42, artifacts_dir: str = "models_artifacts") -> dict:
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)

    df = load_data()
    # Fit preprocessing on full data (unsupervised) for consistent feature space
    prepare_features(df, fit=True, artifacts_dir=adir)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, test_size=cfg["modeling"]["test_size"], val_size=cfg["modeling"]["val_size"], seed=seed
    )

    Xtr_scaled, _ = prepare_features(X_train, fit=False, artifacts_dir=adir)
    Xval_scaled, _ = prepare_features(X_val, fit=False, artifacts_dir=adir)
    Xte_scaled, _ = prepare_features(X_test, fit=False, artifacts_dir=adir)

    Xtr_unscaled = get_unscaled_features(X_train, artifacts_dir=adir)
    Xval_unscaled = get_unscaled_features(X_val, artifacts_dir=adir)
    Xte_unscaled = get_unscaled_features(X_test, artifacts_dir=adir)

    pos = y_train.sum()
    neg = len(y_train) - pos
    spw = neg / max(pos, 1)

    models = {}
    # Logistic Regression (scaled)
    models["logistic_regression"] = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=seed
    )
    # Decision Tree (unscaled)
    models["decision_tree"] = DecisionTreeClassifier(
        class_weight="balanced", random_state=seed, max_depth=8
    )
    # Random Forest (unscaled)
    models["random_forest"] = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1, max_depth=8, min_samples_leaf=1
    )
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=spw, random_state=seed,
            eval_metric="auc", n_jobs=-1, tree_method="hist",
        )
    if LGBMClassifier is not None:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=-1, num_leaves=31,
            class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1,
        )
    models["knn"] = KNeighborsClassifier(n_neighbors=15)

    results = {}
    log_rows = []
    for name, model in models.items():
        t0 = time.time()
        uses_scaled = name in ("logistic_regression", "knn")
        Xtr = Xtr_scaled if uses_scaled else Xtr_unscaled
        Xva = Xval_scaled if uses_scaled else Xval_unscaled
        Xte = Xte_scaled if uses_scaled else Xte_unscaled

        # hyperparam tuning via simple CV on train for a couple
        model.fit(Xtr, y_train)
        # validation proba
        if hasattr(model, "predict_proba"):
            val_proba = model.predict_proba(Xva)[:, 1]
            test_proba = model.predict_proba(Xte)[:, 1]
        else:
            val_proba = None
            test_proba = None
        val_pred = model.predict(Xva)
        test_pred = model.predict(Xte)

        val_m = classification_metrics(y_val, val_pred, val_proba)
        test_m = classification_metrics(y_test, test_pred, test_proba)
        elapsed = time.time() - t0

        # CV on train
        cv = StratifiedKFold(n_splits=cfg["modeling"]["cv_folds"], shuffle=True, random_state=seed)
        try:
            cv_scores = cross_val_score(model, Xtr, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_auc = float(cv_scores.mean())
        except Exception:
            cv_auc = float("nan")

        results[name] = {
            "model": model,
            "val": val_m,
            "test": test_m,
            "cv_auc": cv_auc,
            "time": elapsed,
            "scaled": uses_scaled,
        }
        logger.info("%s: val_auc=%.4f test_auc=%.4f test_recall=%.4f", name,
                    val_m.get("roc_auc", float("nan")), test_m.get("roc_auc", float("nan")),
                    test_m.get("recall", float("nan")))

        # save model
        joblib.dump(model, adir / f"{name}.joblib")

        log_rows.append({
            "model": name,
            "val_roc_auc": val_m.get("roc_auc"),
            "test_roc_auc": test_m.get("roc_auc"),
            "test_recall": test_m.get("recall"),
            "test_precision": test_m.get("precision"),
            "test_f1": test_m.get("f1"),
            "cv_auc": cv_auc,
            "train_time_s": elapsed,
        })

    # save test split for later eval/repro
    X_test.to_parquet(adir / "test_features.parquet", index=False)
    pd.DataFrame({"y_test": y_test}).to_parquet(adir / "test_labels.parquet", index=False)

    # experiment log
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(adir / "experiment_log_classical.csv", index=False)

    # pick best by val roc_auc
    best_name = max(results, key=lambda n: results[n]["val"].get("roc_auc", 0))
    (adir / "best_classical.txt").write_text(best_name)
    logger.info("Best classical model: %s", best_name)

    # save a consolidated metrics json
    summary = {n: {"val": results[n]["val"], "test": results[n]["test"], "cv_auc": results[n]["cv_auc"]} for n in results}
    (adir / "classical_results.json").write_text(json.dumps(summary, indent=2, default=str))

    return results, X_test, y_test