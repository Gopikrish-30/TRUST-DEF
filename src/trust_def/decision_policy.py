"""Phase 7 — selective decision policy and risk-coverage analysis.

Compares a trust-aware selective policy against a raw-confidence baseline:
  * risk-coverage curves (selective risk = error rate among ACCEPTED records)
  * area under the risk-coverage curve (AURC; lower is better)
  * risk at fixed coverage and coverage at fixed target risk

Thresholds are selected on VALIDATION; curves are reported on TEST.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config_loader import Config
from .trust_score import fit_normalisers, weighted_trust_score
from .uncertainty import max_softmax_probability
from .utils import get_logger, write_json

LOG = get_logger("trust_def.decision_policy")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integration compatible across NumPy versions."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def risk_coverage_curve(acceptance_score: np.ndarray, correct: np.ndarray) -> dict[str, Any]:
    """Sort by acceptance score (desc) and sweep coverage from high->low.

    Higher acceptance_score => more trusted => accepted first.
    """
    order = np.argsort(-acceptance_score)
    correct_sorted = correct[order]
    n = len(correct)
    cum_correct = np.cumsum(correct_sorted)
    k = np.arange(1, n + 1)
    coverage = k / n
    selective_risk = 1.0 - cum_correct / k
    aurc = float(_trapz(selective_risk, coverage))
    return {
        "coverage": coverage.tolist(),
        "selective_risk": selective_risk.tolist(),
        "aurc": aurc,
        "full_coverage_risk": float(1.0 - correct.mean()),
    }


def risk_at_coverage(curve: dict[str, Any], target_coverage: float) -> float:
    cov = np.asarray(curve["coverage"])
    risk = np.asarray(curve["selective_risk"])
    i = int(np.searchsorted(cov, target_coverage, side="left"))
    i = min(max(i, 0), len(risk) - 1)
    return float(risk[i])


def coverage_at_risk(curve: dict[str, Any], target_risk: float) -> float:
    cov = np.asarray(curve["coverage"])
    risk = np.asarray(curve["selective_risk"])
    ok = np.where(risk <= target_risk)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def _downsample(curve: dict[str, Any], n_points: int = 200) -> dict[str, Any]:
    cov = np.asarray(curve["coverage"])
    risk = np.asarray(curve["selective_risk"])
    idx = np.linspace(0, len(cov) - 1, min(n_points, len(cov))).astype(int)
    return {
        "coverage": cov[idx].tolist(),
        "selective_risk": risk[idx].tolist(),
        "aurc": curve["aurc"],
        "full_coverage_risk": curve["full_coverage_risk"],
    }


def evaluate_policies(
    proba_test: np.ndarray,
    preds_test: np.ndarray,
    y_test: np.ndarray,
    proba_val: np.ndarray,
    weights: dict[str, float],
    target_coverage: float = 0.8,
    target_risk: float = 0.01,
) -> dict[str, Any]:
    correct = (preds_test == y_test).astype(float)

    # Baseline acceptance score: raw max softmax probability.
    baseline_score = max_softmax_probability(proba_test)

    # Trust-aware acceptance score: weighted trust score (OOD defaults to 1-MSP).
    norms = fit_normalisers(proba_val)
    trust = weighted_trust_score(proba_test, norms, None, None, weights)

    results: dict[str, Any] = {}
    for name, score in (("raw_confidence", baseline_score), ("trust_score", trust)):
        curve = risk_coverage_curve(score, correct)
        results[name] = {
            "aurc": curve["aurc"],
            "full_coverage_risk": curve["full_coverage_risk"],
            f"risk_at_coverage_{target_coverage}": risk_at_coverage(curve, target_coverage),
            f"coverage_at_risk_{target_risk}": coverage_at_risk(curve, target_risk),
            "curve": _downsample(curve),
        }
    results["trust_improves_over_baseline"] = bool(
        results["trust_score"]["aurc"] < results["raw_confidence"]["aurc"]
    )
    return results


def run(config: Config) -> Path:
    from .utils import read_json

    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json")
    weights = config["trust"]["weighted_score"]
    results: dict[str, Any] = {"dataset": config["dataset"]["name"], "models": []}

    for art in manifest["runs"]:
        if "error" in art:
            continue
        parts = art.get("partitions", {})
        if "test" not in parts or "validation" not in parts:
            continue
        with np.load(parts["test"], allow_pickle=False) as d:
            proba_t, preds_t, y_t = d["proba"], d["preds"], d["y_true"]
        with np.load(parts["validation"], allow_pickle=False) as d:
            proba_v = d["proba"]
        res = evaluate_policies(proba_t, preds_t, y_t, proba_v, weights)
        res = {"model": art["model"], "task": art["task"], "seed": art["seed"], "policies": res}
        results["models"].append(res)
        LOG.info(
            "%s/%s/seed%s AURC raw=%.4f trust=%.4f improved=%s",
            art["model"], art["task"], art["seed"],
            res["policies"]["raw_confidence"]["aurc"],
            res["policies"]["trust_score"]["aurc"],
            res["policies"]["trust_improves_over_baseline"],
        )

    out = config.path("metrics_dir") / f"risk_coverage_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Risk-coverage metrics -> %s", out)
    return out
