"""Phase 8 — controlled robustness / perturbation evaluation.

Applies well-defined, bounded perturbations to the RAW test partition, re-runs the
trained model + fitted preprocessor, and measures how detection accuracy,
predictive uncertainty, and the trust score degrade.

Perturbation families (each explicitly defined; see docs/threat_model.md §3):
  * gaussian_noise  — additive N(0, (sigma*std_f)^2) per numeric feature
  * scaling         — multiply a feature subset by a factor (volume inflation)
  * missing         — set a feature subset to NaN (handled by median imputer)
  * zeroing         — set a feature subset to 0 (feature drop-out)

IMPORTANT (threat-model caveat): a perturbed tabular flow vector is a SYNTHETIC
sensitivity probe, not a realistic packet-level attack. Results are reported as
sensitivity, with validity limitations stated. Perturbations are generated from a
dedicated RNG seed and applied only to test copies (no train/test contamination).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config_loader import Config
from .datasets import load_bundle
from .preprocessing import load_pipeline, transform
from .trust_score import fit_normalisers, weighted_trust_score
from .uncertainty import predictive_entropy
from .utils import get_logger, read_json, write_json

LOG = get_logger("trust_def.robustness")


def _perturb(
    X: np.ndarray, kind: str, magnitude: float, feat_idx: list[int], std: np.ndarray, rng
) -> np.ndarray:
    Xp = X.copy()
    cols = feat_idx if feat_idx else list(range(X.shape[1]))
    if kind == "gaussian_noise":
        noise = rng.normal(0.0, 1.0, size=(X.shape[0], len(cols))) * (magnitude * std[cols])
        Xp[:, cols] = Xp[:, cols] + noise
    elif kind == "scaling":
        Xp[:, cols] = Xp[:, cols] * magnitude
    elif kind == "missing":
        Xp[:, cols] = np.nan
    elif kind == "zeroing":
        Xp[:, cols] = 0.0
    else:
        raise ValueError(f"Unknown perturbation kind: {kind}")
    return Xp


def _metrics(model, pipe, config, X_raw, y_true, norms, weights) -> dict[str, Any]:
    Xt = pipe.transform(X_raw)
    Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    proba = model.predict_proba(Xt)
    preds = model.predict(Xt)
    acc = float((preds.astype(str) == y_true.astype(str)).mean())
    ent = float(predictive_entropy(proba).mean())
    trust = float(weighted_trust_score(proba, norms, None, None, weights).mean())
    return {"accuracy": acc, "mean_entropy": ent, "mean_trust": trust}


def run(config: Config, model: str = "random_forest", task: str = "binary") -> Path:
    seed = config.primary_seed
    rng = np.random.default_rng(seed)
    bundle = load_bundle(config)
    pipe = load_pipeline(config)
    features = config.model_features

    model_path = (
        config.path("processed_dir") / "models"
        / f"{config['dataset']['name']}_{model}_{task}_seed{seed}.joblib"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run 'train' first.")
    clf = joblib.load(model_path)

    test = bundle["test"]
    X_raw = test.X[features].to_numpy(dtype="float64")
    y_true = test.y_binary if task == "binary" else test.y_multiclass

    # Normalisers for the trust score are fit on validation (never test).
    val_pred = config.path("predictions_dir") / (
        f"pred_{config['dataset']['name']}_{model}_{task}_seed{seed}_validation.npz"
    )
    with np.load(val_pred, allow_pickle=False) as d:
        norms = fit_normalisers(d["proba"])
    weights = config["trust"]["weighted_score"]

    std = X_raw.std(axis=0)
    std[std == 0] = 1.0

    # Perturbation grid: a few families x magnitudes. Feature subset = heavy-tail
    # volume features (log1p set) where perturbation is most meaningful.
    pcfg = config.get("robustness", {}) or {}
    target_feats = pcfg.get("target_features") or config["preprocessing"].get("log1p_features", [])
    feat_idx = [features.index(f) for f in target_feats if f in features]
    grid = pcfg.get("grid") or [
        {"kind": "gaussian_noise", "magnitudes": [0.0, 0.25, 0.5, 1.0, 2.0]},
        {"kind": "scaling", "magnitudes": [1.0, 1.5, 2.0, 5.0]},
        {"kind": "missing", "magnitudes": [1.0]},
        {"kind": "zeroing", "magnitudes": [1.0]},
    ]

    clean = _metrics(clf, pipe, config, X_raw, y_true, norms, weights)
    results: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "model": model, "task": task, "seed": seed,
        "target_features": target_feats,
        "clean": clean,
        "note": "Synthetic feature-level sensitivity probe, not a realistic packet attack.",
        "curves": {},
    }

    for spec in grid:
        kind = spec["kind"]
        curve = []
        for mag in spec["magnitudes"]:
            Xp = _perturb(X_raw, kind, mag, feat_idx, std, rng)
            m = _metrics(clf, pipe, config, Xp, y_true, norms, weights)
            m["magnitude"] = mag
            m["accuracy_drop"] = clean["accuracy"] - m["accuracy"]
            m["trust_drop"] = clean["mean_trust"] - m["mean_trust"]
            curve.append(m)
        results["curves"][kind] = curve
        LOG.info(
            "%s: acc %.4f -> %.4f (max drop %.4f), trust drop up to %.4f",
            kind, clean["accuracy"], curve[-1]["accuracy"],
            max(c["accuracy_drop"] for c in curve),
            max(c["trust_drop"] for c in curve),
        )

    out = config.path("metrics_dir") / f"robustness_{config['dataset']['name']}_{model}_{task}.json"
    write_json(results, out)
    LOG.info("Robustness metrics -> %s", out)
    return out
