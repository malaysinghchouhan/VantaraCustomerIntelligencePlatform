"""Deep learning models: ANN, LSTM, Autoencoder."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.features.preprocess import prepare_features
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import callbacks, layers
except Exception as e:  # pragma: no cover
    tf = None
    logger.warning("TensorFlow not available: %s", e)


def _seed(seed: int):
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def train_ann(seed: int = 42, artifacts_dir: str = "models_artifacts") -> dict:
    if tf is None:
        return {}
    _seed(seed)
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg["paths"]["processed_data"])
    prepare_features(df, fit=True, artifacts_dir=adir)
    X_train, X_test, y_train, y_test = train_test_split(df, df["churn"].values, test_size=0.2, stratify=df["churn"].values, random_state=seed)

    Xtr = prepare_features(X_train, fit=False, artifacts_dir=adir)[0]
    Xte = prepare_features(X_test, fit=False, artifacts_dir=adir)[0]

    model = keras.Sequential([
        layers.Input(shape=(Xtr.shape[1],)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(Xtr, y_train, validation_split=0.15, epochs=60, batch_size=32, callbacks=[es], verbose=0)

    proba = model.predict(Xte, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    from src.models.metrics import classification_metrics
    mets = classification_metrics(y_test, pred, proba)
    model.save(adir / "ann.keras")
    # save history
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    (adir / "ann_history.json").write_text(json.dumps(hist))
    logger.info("ANN: AUC=%.4f recall=%.4f", mets.get("roc_auc"), mets.get("recall"))
    return {"metrics": mets, "history": hist}


def _build_sequences(transactions: pd.DataFrame, labels: pd.Series, max_len: int = 20):
    """Build padded sequences of [revenue, gap_days, qty] per customer."""
    seqs = []
    ys = []
    for cust, g in transactions.groupby("Customer ID"):
        g = g.sort_values("InvoiceDate")
        rev = g["Quantity"] * g["Price"]
        gaps = g["InvoiceDate"].diff().dt.days.fillna(0).values
        arr = np.column_stack([rev.values, gaps, g["Quantity"].values]).astype(float)
        # pad/truncate
        if len(arr) > max_len:
            arr = arr[-max_len:]
        pad = max_len - len(arr)
        if pad > 0:
            arr = np.vstack([np.zeros((pad, 3)), arr])
        seqs.append(arr)
        ys.append(labels.get(cust, 0))
    X = np.array(seqs)
    y = np.array(ys)
    return X, y


def train_lstm(seed: int = 42, artifacts_dir: str = "models_artifacts", max_len: int = 20) -> dict:
    if tf is None:
        return {}
    _seed(seed)
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)

    # Load cleaned transactions
    cleaned = pd.read_parquet(cfg["paths"]["interim_data"])
    features = pd.read_parquet(cfg["paths"]["processed_data"])
    label_map = dict(zip(features["Customer ID"], features["churn"]))

    # filter to customers in features
    cleaned = cleaned[cleaned["Customer ID"].isin(features["Customer ID"])]

    X, y = _build_sequences(cleaned, label_map, max_len=max_len)
    # scale features per-timestep using global scaler
    n, t, f = X.shape
    scaler = StandardScaler()
    Xr = X.reshape(-1, f)
    Xr = scaler.fit_transform(Xr)
    X = Xr.reshape(n, t, f)
    joblib.dump(scaler, adir / "lstm_scaler.joblib")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    model = keras.Sequential([
        layers.Input(shape=(max_len, 3)),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_split=0.15, epochs=40, batch_size=32, callbacks=[es], verbose=0)

    proba = model.predict(X_test, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    from src.models.metrics import classification_metrics
    mets = classification_metrics(y_test, pred, proba)
    model.save(adir / "lstm.keras")
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    (adir / "lstm_history.json").write_text(json.dumps(hist))
    logger.info("LSTM: AUC=%.4f recall=%.4f", mets.get("roc_auc"), mets.get("recall"))
    return {"metrics": mets}


def train_autoencoder(seed: int = 42, artifacts_dir: str = "models_artifacts") -> dict:
    if tf is None:
        return {}
    _seed(seed)
    cfg = load_config()
    adir = Path(artifacts_dir)
    adir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg["paths"]["processed_data"])
    prepare_features(df, fit=True, artifacts_dir=adir)
    X_train, X_test = train_test_split(df, test_size=0.2, random_state=seed)
    Xtr = prepare_features(X_train, fit=False, artifacts_dir=adir)[0]
    Xte = prepare_features(X_test, fit=False, artifacts_dir=adir)[0]

    input_dim = Xtr.shape[1]
    inp = layers.Input(shape=(input_dim,))
    enc = layers.Dense(32, activation="relu")(inp)
    enc = layers.Dense(16, activation="relu")(enc)
    dec = layers.Dense(32, activation="relu")(enc)
    dec = layers.Dense(input_dim, activation="linear")(dec)
    ae = keras.Model(inp, dec)
    ae.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    ae.fit(Xtr, Xtr, validation_split=0.15, epochs=60, batch_size=32, callbacks=[es], verbose=0)

    # reconstruction error
    recon = ae.predict(Xtr, verbose=0)
    err = np.mean((Xtr.values - recon) ** 2, axis=1)
    threshold = float(np.percentile(err, 95))
    # test
    recon_te = ae.predict(Xte, verbose=0)
    err_te = np.mean((Xte.values - recon_te) ** 2, axis=1)
    anomalies = int((err_te > threshold).sum())
    ae.save(adir / "autoencoder.keras")
    joblib.dump(threshold, adir / "ae_threshold.joblib")
    (adir / "ae_threshold.json").write_text(json.dumps({"threshold": threshold}))
    logger.info("Autoencoder: threshold=%.6f test_anomalies=%d", threshold, anomalies)
    return {"threshold": threshold, "test_anomalies": anomalies}