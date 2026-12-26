"""Phase 3 — preprocessing fitted on TRAIN ONLY.

The cardinal reproducibility rule (research-plan Section 5.4): imputation,
encoding, and scaling parameters are estimated from the training partition and
then applied unchanged to calibration/validation/test/holdout. This module
builds a scikit-learn Pipeline, fits it on train, and persists it so every
downstream step uses identical transforms.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config_loader import Config
from .utils import get_logger, write_json

LOG = get_logger("trust_def.preprocess")


class Log1pColumns(BaseEstimator, TransformerMixin):
    """Apply log1p to specified columns (by index). Stateless but fit-compatible.

    Heavy-tailed NetFlow counters (bytes, packets, throughput) are log-compressed
    before scaling. Negative values (should not occur) are clipped at 0 first.
    """

    def __init__(self, log_idx: list[int]):
        self.log_idx = list(log_idx)

    def fit(self, X, y=None):  # noqa: D401
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64").copy()
        if self.log_idx:
            cols = X[:, self.log_idx]
            cols = np.clip(cols, a_min=0.0, a_max=None)
            X[:, self.log_idx] = np.log1p(cols)
        # Defensive: replace any residual non-finite values (e.g. inf rates from
        # near-zero-duration flows that survived upstream clipping). nan/inf -> 0;
        # this runs before the scaler, which cannot accept non-finite input.
        if not np.isfinite(X).all():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X


def build_pipeline(config: Config) -> Pipeline:
    features = config.model_features
    pcfg = config["preprocessing"]
    log_feats = [f for f in pcfg.get("log1p_features", []) if f in features]
    log_idx = [features.index(f) for f in log_feats]

    scaler_name = pcfg.get("scaler", "standard")
    if scaler_name == "standard":
        scaler = StandardScaler()
    elif scaler_name == "minmax":
        scaler = MinMaxScaler()
    elif scaler_name == "none":
        scaler = "passthrough"
    else:
        raise ValueError(f"Unknown scaler: {scaler_name}")

    steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", Log1pColumns(log_idx)),
    ]
    if scaler != "passthrough":
        steps.append(("scale", scaler))
    return Pipeline(steps)


def fit_transform_train(
    config: Config, X_train: pd.DataFrame | np.ndarray
) -> tuple[Pipeline, np.ndarray]:
    pipe = build_pipeline(config)
    fdtype = config["preprocessing"].get("float_dtype", "float32")
    arr = X_train[config.model_features].to_numpy(dtype=fdtype) if isinstance(X_train, pd.DataFrame) else np.asarray(X_train, dtype=fdtype)
    Xt = pipe.fit_transform(arr)
    return pipe, Xt.astype(fdtype)


def transform(config: Config, pipe: Pipeline, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    fdtype = config["preprocessing"].get("float_dtype", "float32")
    arr = X[config.model_features].to_numpy(dtype=fdtype) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=fdtype)
    Xt = pipe.transform(arr)
    return Xt.astype(fdtype)


def save_pipeline(config: Config, pipe: Pipeline) -> Path:
    pdir = config.path("processed_dir")
    pdir.mkdir(parents=True, exist_ok=True)
    path = pdir / f"preprocessor_{config['dataset']['name']}.joblib"
    joblib.dump(pipe, path)

    # Persist the exact feature schema used, for provenance + inference parity.
    schema = {
        "model_features": config.model_features,
        "dropped_identifiers": config.identifier_features,
        "dropped_leakage": config.leakage_features,
        "scaler": config["preprocessing"].get("scaler"),
        "log1p_features": config["preprocessing"].get("log1p_features", []),
    }
    write_json(schema, pdir / f"feature_schema_{config['dataset']['name']}.json")
    LOG.info("Saved preprocessor -> %s", path)
    return path


def load_pipeline(config: Config) -> Pipeline:
    path = config.path("processed_dir") / f"preprocessor_{config['dataset']['name']}.joblib"
    return joblib.load(path)
