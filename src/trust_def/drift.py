"""Phase 6 — distribution-shift indicators.

Covariate-shift detection on numeric features between a reference distribution
(training partition) and an evaluation partition. Two defensible methods:

  * PSI  — Population Stability Index (binned)
  * JS   — Jensen-Shannon divergence on histogram estimates

These detect COVARIATE shift, not confirmed concept drift (research-plan 6.4).
The module is explicit about that distinction in its output.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .datasets import load_bundle
from .utils import get_logger, write_json

LOG = get_logger("trust_def.drift")

_EPS = 1e-9


def _bin_edges(ref: np.ndarray, n_bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    if len(edges) < 3:  # near-constant feature
        edges = np.array([ref.min() - 1e-6, ref.mean(), ref.max() + 1e-6])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _hist(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(x, bins=edges)
    p = counts.astype("float64")
    p = p / (p.sum() + _EPS)
    return np.clip(p, _EPS, 1.0)


def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    edges = _bin_edges(ref, n_bins)
    p, q = _hist(ref, edges), _hist(cur, edges)
    return float(((p - q) * np.log(p / q)).sum())


def js_divergence(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    edges = _bin_edges(ref, n_bins)
    p, q = _hist(ref, edges), _hist(cur, edges)
    m = 0.5 * (p + q)
    kl = lambda a, b: float((a * np.log(a / b)).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def feature_drift(
    ref: pd.DataFrame, cur: pd.DataFrame, features: list[str], n_bins: int = 10
) -> dict[str, Any]:
    per_feature: dict[str, dict[str, float]] = {}
    for f in features:
        r = ref[f].to_numpy(dtype="float64")
        c = cur[f].to_numpy(dtype="float64")
        per_feature[f] = {"psi": psi(r, c, n_bins), "js": js_divergence(r, c, n_bins)}
    psis = np.array([v["psi"] for v in per_feature.values()])
    return {
        "per_feature": per_feature,
        "summary": {
            "mean_psi": float(psis.mean()),
            "max_psi": float(psis.max()),
            # PSI convention: >0.1 moderate, >0.25 significant shift.
            "features_psi_gt_0.1": int((psis > 0.1).sum()),
            "features_psi_gt_0.25": int((psis > 0.25).sum()),
        },
        "note": "Detects covariate shift only; not confirmed concept drift (needs labels).",
    }


def run(config: Config) -> Path:
    bundle = load_bundle(config)
    ref = bundle["train"].X
    features = config.model_features
    results: dict[str, Any] = {"dataset": config["dataset"]["name"], "reference": "train", "comparisons": {}}

    for part in ("validation", "test", "unknown_holdout"):
        if part in bundle.partitions:
            results["comparisons"][part] = feature_drift(ref, bundle[part].X, features)
            LOG.info(
                "drift train->%s mean_PSI=%.4f max_PSI=%.4f",
                part,
                results["comparisons"][part]["summary"]["mean_psi"],
                results["comparisons"][part]["summary"]["max_psi"],
            )

    out = config.path("metrics_dir") / f"drift_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Drift metrics -> %s", out)
    return out
