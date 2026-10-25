"""Phase 5 — probability calibration.

Temperature scaling fit on the DEDICATED calibration partition (never test).
Reports ECE (binned), Brier score, and NLL before and after calibration, plus
reliability-diagram bin data saved for figure rendering.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from .config_loader import Config
from .utils import get_logger, write_json

LOG = get_logger("trust_def.calibration")

_EPS = 1e-12


def _softmax_from_logits(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _logits_from_proba(proba: np.ndarray) -> np.ndarray:
    """Recover pseudo-logits from probabilities (log). Temperature scaling only
    needs a monotonic transform; log(proba) is sufficient and stable."""
    return np.log(np.clip(proba, _EPS, 1.0))


def fit_temperature(proba_cal: np.ndarray, y_cal_idx: np.ndarray) -> float:
    """Fit a single scalar temperature T>0 minimising NLL on calibration data."""
    logits = _logits_from_proba(proba_cal)
    n = len(y_cal_idx)

    def nll(log_t: float) -> float:
        t = np.exp(log_t)  # enforce T>0
        p = _softmax_from_logits(logits / t)
        return float(-np.log(p[np.arange(n), y_cal_idx] + _EPS).mean())

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    logits = _logits_from_proba(proba)
    return _softmax_from_logits(logits / temperature)


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, float]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    diagram: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if not mask.any():
            diagram.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": 0,
                            "confidence": 0.0, "accuracy": 0.0})
            continue
        conf = float(confidences[mask].mean())
        acc = float(correct[mask].mean())
        w = mask.sum() / n
        ece += w * abs(acc - conf)
        diagram.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": int(mask.sum()),
                        "confidence": conf, "accuracy": acc})
    return float(ece), diagram


def brier_score(proba: np.ndarray, y_idx: np.ndarray, n_classes: int) -> float:
    onehot = np.zeros((len(y_idx), n_classes))
    onehot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def nll(proba: np.ndarray, y_idx: np.ndarray) -> float:
    p = proba[np.arange(len(y_idx)), y_idx]
    return float(-np.log(np.clip(p, _EPS, 1.0)).mean())


def _metrics(proba: np.ndarray, y_idx: np.ndarray, n_classes: int, n_bins: int):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    ece, diagram = expected_calibration_error(conf, correct, n_bins)
    return {
        "ece": ece,
        "brier": brier_score(proba, y_idx, n_classes),
        "nll": nll(proba, y_idx),
        "accuracy": float(correct.mean()),
    }, diagram


def calibrate_run(
    classes: list[str],
    proba_cal: np.ndarray, y_cal: np.ndarray,
    proba_test: np.ndarray, y_test: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    cls_index = {c: i for i, c in enumerate(classes)}
    y_cal_idx = np.array([cls_index[c] for c in y_cal])
    y_test_idx = np.array([cls_index[c] for c in y_test])
    nc = len(classes)

    pre, pre_diag = _metrics(proba_test, y_test_idx, nc, n_bins)
    T = fit_temperature(proba_cal, y_cal_idx)
    proba_test_cal = apply_temperature(proba_test, T)
    post, post_diag = _metrics(proba_test_cal, y_test_idx, nc, n_bins)

    return {
        "temperature": T,
        "uncalibrated": pre,
        "calibrated": post,
        "reliability_uncalibrated": pre_diag,
        "reliability_calibrated": post_diag,
    }


def run(config: Config) -> Path:
    from .utils import read_json

    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json")
    n_bins = config["calibration"].get("ece_bins", 15)
    results: dict[str, Any] = {"dataset": config["dataset"]["name"], "models": []}

    for art in manifest["runs"]:
        if "error" in art or "calibration" not in art.get("partitions", {}):
            continue
        classes = art["classes"]
        with np.load(art["partitions"]["calibration"], allow_pickle=False) as d:
            proba_cal, y_cal = d["proba"], d["y_true"]
        with np.load(art["partitions"]["test"], allow_pickle=False) as d:
            proba_test, y_test = d["proba"], d["y_true"]
        res = calibrate_run(classes, proba_cal, y_cal, proba_test, y_test, n_bins)
        res.update({"model": art["model"], "task": art["task"], "seed": art["seed"]})
        results["models"].append(res)
        LOG.info(
            "%s/%s/seed%s ECE %.4f -> %.4f (T=%.3f)",
            art["model"], art["task"], art["seed"],
            res["uncalibrated"]["ece"], res["calibrated"]["ece"], res["temperature"],
        )

    out = config.path("metrics_dir") / f"calibration_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Calibration metrics -> %s", out)
    return out
