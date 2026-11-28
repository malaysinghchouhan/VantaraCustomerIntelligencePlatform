"""Clustering: KMeans + GMM/DBSCAN with profiling."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_segmentation(artifacts_dir: str = "models_artifacts", k_range=range(2, 9)) -> dict:
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg["paths"]["processed_data"])

    # features for clustering (scaled)
    from src.features.preprocess import (
        prepare_features,
    )
    try:
        X = prepare_features(df, fit=False, artifacts_dir=adir)[0]
    except Exception:
        prepare_features(df, fit=True, artifacts_dir=adir)
        X = prepare_features(df, fit=False, artifacts_dir=adir)[0]

    # KMeans: choose k by silhouette
    best_k, best_score = None, -1
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        sil = silhouette_score(X, labels)
        scores[k] = sil
        if sil > best_score:
            best_score = sil
            best_k = k
    logger.info("KMeans best k=%s silhouette=%.4f", best_k, best_score)

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    km_labels = km_final.fit_predict(X)
    dbi = davies_bouldin_score(X, km_labels)

    # GMM
    gmm = GaussianMixture(n_components=best_k, random_state=42)
    gmm_labels = gmm.fit_predict(X)
    gmm_sil = silhouette_score(X, gmm_labels) if len(set(gmm_labels)) > 1 else float("nan")

    # DBSCAN (density)
    db = DBSCAN(eps=1.5, min_samples=10)
    db_labels = db.fit_predict(X)

    # Save
    joblib.dump(km_final, adir / "kmeans.joblib")
    joblib.dump(gmm, adir / "gmm.joblib")
    joblib.dump(db, adir / "dbscan.joblib")

    # Profiles for KMeans
    profile_df = df.copy()
    profile_df["segment"] = km_labels
    # business-readable labels based on recency/frequency/monetary
    seg_summary = profile_df.groupby("segment").agg(
        n_customers=("Customer ID", "count"),
        recency_mean=("recency", "mean"),
        frequency_mean=("frequency", "mean"),
        monetary_mean=("monetary_total", "mean"),
        engagement_mean=("engagement_score", "mean"),
        churn_rate=("churn", "mean"),
    ).round(2)
    # assign names (ensure uniqueness)
    name_map = {}
    used = set()
    for seg, row in seg_summary.iterrows():
        if row["monetary_mean"] > profile_df["monetary_total"].quantile(0.75) and row["recency_mean"] < profile_df["recency"].median():
            name = "Champions"
        elif row["recency_mean"] > profile_df["recency"].quantile(0.75):
            name = "Lapsed / At Risk"
        elif row["frequency_mean"] > profile_df["frequency"].quantile(0.75):
            name = "Loyal High-Frequency"
        elif row["monetary_mean"] < profile_df["monetary_total"].median():
            name = "Low Value"
        else:
            name = "Mid-Value Regular"
        if name in used:
            name = f"{name} ({seg})"
        used.add(name)
        name_map[int(seg)] = name
    seg_summary["label"] = [name_map[int(s)] for s in seg_summary.index]

    # Save assignments
    assignments = pd.DataFrame({"Customer ID": df["Customer ID"].values, "segment": km_labels, "segment_label": [name_map[int(s)] for s in km_labels]})
    assignments.to_parquet(adir / "segment_assignments.parquet", index=False)
    seg_summary.to_csv(adir / "segment_summary.csv")
    (adir / "segment_name_map.json").write_text(json.dumps(name_map))

    result = {
        "best_k": int(best_k),
        "kmeans_silhouette": float(best_score),
        "kmeans_dbi": float(dbi),
        "gmm_silhouette": float(gmm_sil),
        "n_dbscan_clusters": int(len(set(db_labels)) - (1 if -1 in db_labels else 0)),
        "segment_summary": seg_summary.to_dict(),
        "name_map": name_map,
    }
    (adir / "segmentation_results.json").write_text(json.dumps(result, indent=2, default=str))
    logger.info("Segmentation done: %d segments", best_k)
    return result