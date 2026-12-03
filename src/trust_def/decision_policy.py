"""Phase 7 — selective decision policy and tie-aware risk-coverage analysis.

Compares a trust-aware selective policy against a raw-confidence baseline:
  * tie-aware risk-coverage curves (identical confidence scores grouped into
    complete tie blocks so partial-tie ordering is impossible)
  * area under the risk-coverage curve (AURC; right-continuous step integral
    across complete tie-block coverages on (0, 1])
  * retrospective test-curve risk at fixed coverage and coverage at target risk
  * validation-calibrated ACCEPT/DEFER threshold evaluation on untouched test data

Empirical risk at or below a nominal target on validation is an empirical
operating point and NOT a formal distribution-free statistical risk guarantee.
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


def _validate_inputs(
    acceptance_score: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(acceptance_score, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if scores.ndim != 1 or corr.ndim != 1:
        raise ValueError("acceptance_score and correct must be 1-D arrays.")
    if len(scores) != len(corr):
        raise ValueError(f"Length mismatch: scores={len(scores)} vs correct={len(corr)}.")
    if len(scores) > 0:
        if not np.isfinite(scores).all():
            raise ValueError("acceptance_score contains NaN or infinite values.")
        if not np.isfinite(corr).all():
            raise ValueError("correct contains NaN or infinite values.")
        if ((corr < 0.0) | (corr > 1.0)).any():
            raise ValueError("correct values must lie in [0, 1].")
    return scores, corr


def risk_coverage_curve(acceptance_score: np.ndarray, correct: np.ndarray) -> dict[str, Any]:
    """Build tie-aware risk-coverage curve sorted descending by acceptance_score.

    Observations sharing identical acceptance_score are grouped into complete
    tie blocks so that acceptance semantics match ``score >= threshold`` everywhere
    and arbitrary tie-breaking cannot produce unattainable operating points.
    AURC is computed as the exact integral of the right-continuous step curve on
    (0, 1]: sum_b (cov_b - cov_{b-1}) * selective_risk_b.
    """
    scores, corr = _validate_inputs(acceptance_score, correct)
    n = len(scores)
    if n == 0:
        return {
            "n": 0,
            "n_unique_scores": 0,
            "coverage": [],
            "selective_risk": [],
            "thresholds": [],
            "accepted_counts": [],
            "aurc": float("nan"),
            "full_coverage_risk": float("nan"),
            "tie_aware": True,
            "aurc_convention": "right_continuous_tie_block_step",
        }

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    c_sorted = corr[order]
    cum_correct = np.cumsum(c_sorted)

    block_ends = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])
    accepted = block_ends + 1
    coverage = accepted.astype(np.float64) / float(n)
    selective_risk = 1.0 - cum_correct[block_ends] / accepted.astype(np.float64)
    thresholds = s_sorted[block_ends]

    dcov = np.diff(np.r_[0.0, coverage])
    aurc = float(np.sum(dcov * selective_risk))

    return {
        "n": int(n),
        "n_unique_scores": int(len(block_ends)),
        "coverage": coverage.tolist(),
        "selective_risk": selective_risk.tolist(),
        "thresholds": thresholds.tolist(),
        "accepted_counts": accepted.tolist(),
        "aurc": aurc,
        "full_coverage_risk": float(1.0 - corr.mean()),
        "tie_aware": True,
        "aurc_convention": "right_continuous_tie_block_step",
    }


def risk_at_coverage(curve: dict[str, Any], target_coverage: float) -> float:
    cov = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    if len(cov) == 0:
        return float("nan")
    i = int(np.searchsorted(cov, target_coverage, side="left"))
    i = min(max(i, 0), len(risk) - 1)
    return float(risk[i])


def coverage_at_risk(curve: dict[str, Any], target_risk: float) -> float:
    cov = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    if len(cov) == 0:
        return 0.0
    ok = np.where(risk <= target_risk)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def calibrate_acceptance_threshold(
    acceptance_score_val: np.ndarray,
    correct_val: np.ndarray,
    target_risk: float = 0.01,
) -> dict[str, Any]:
    """Select the lowest confidence threshold tau on VALIDATION where complete-tie-block
    acceptance (score >= tau) achieves empirical validation risk <= target_risk.

    Falls back to conservative full abstention (tau strictly above max score,
    0 accepted) if no tie-safe threshold satisfies the empirical bound.
    """
    scores, corr = _validate_inputs(acceptance_score_val, correct_val)
    n = len(scores)
    if n == 0:
        return {
            "feasible": False,
            "threshold": None,
            "nominal_risk_target": float(target_risk),
            "val_n": 0,
            "val_accepted": 0,
            "val_coverage": 0.0,
            "val_empirical_risk": None,
            "note": "Empty validation array; full abstention.",
        }

    curve = risk_coverage_curve(scores, corr)
    cov = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    thresholds = np.asarray(curve["thresholds"], dtype=np.float64)
    accepted_counts = np.asarray(curve["accepted_counts"], dtype=np.int64)

    ok = np.where(risk <= target_risk)[0]
    if not len(ok):
        tau_abstain = float(np.max(scores)) + 1.0
        return {
            "feasible": False,
            "threshold": tau_abstain,
            "nominal_risk_target": float(target_risk),
            "val_n": int(n),
            "val_accepted": 0,
            "val_coverage": 0.0,
            "val_empirical_risk": None,
            "note": "No complete tie-block cutoff satisfies empirical target risk; full abstention.",
        }

    best = int(ok.max())
    tau = float(thresholds[best])
    mask = scores >= tau
    val_acc = int(mask.sum())
    val_err = float(1.0 - corr[mask].mean()) if val_acc > 0 else None
    assert val_acc == int(accepted_counts[best])
    assert val_err is not None and val_err <= target_risk + 1e-12

    return {
        "feasible": True,
        "threshold": tau,
        "nominal_risk_target": float(target_risk),
        "val_n": int(n),
        "val_accepted": val_acc,
        "val_coverage": float(cov[best]),
        "val_empirical_risk": float(val_err),
        "note": "Empirical validation operating point (tie-safe under score >= threshold); not a formal distribution-free risk guarantee.",
    }


def evaluate_threshold_policy(
    acceptance_score: np.ndarray,
    correct: np.ndarray,
    threshold: float | None,
    nominal_risk_target: float = 0.01,
) -> dict[str, Any]:
    """Apply fixed ACCEPT (score >= threshold) vs DEFER (< threshold) gate on untouched data."""
    scores, corr = _validate_inputs(acceptance_score, correct)
    n = len(scores)
    if n == 0 or threshold is None:
        return {
            "threshold": threshold,
            "nominal_risk_target": float(nominal_risk_target),
            "n_total": int(n),
            "n_accepted": 0,
            "n_deferred": int(n),
            "coverage": 0.0,
            "deferred_rate": 1.0 if n > 0 else 0.0,
            "empirical_risk": None,
            "deferred_error_rate": float(1.0 - corr.mean()) if n > 0 else None,
        }

    accept_mask = scores >= threshold
    defer_mask = ~accept_mask
    n_acc = int(accept_mask.sum())
    n_def = int(defer_mask.sum())
    return {
        "threshold": float(threshold),
        "nominal_risk_target": float(nominal_risk_target),
        "n_total": int(n),
        "n_accepted": n_acc,
        "n_deferred": n_def,
        "coverage": float(n_acc / n),
        "deferred_rate": float(n_def / n),
        "empirical_risk": float(1.0 - corr[accept_mask].mean()) if n_acc > 0 else None,
        "deferred_error_rate": float(1.0 - corr[defer_mask].mean()) if n_def > 0 else None,
    }


def _downsample(curve: dict[str, Any], n_points: int = 200) -> dict[str, Any]:
    cov = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    if len(cov) == 0:
        return {
            "coverage": [],
            "selective_risk": [],
            "aurc": curve["aurc"],
            "full_coverage_risk": curve["full_coverage_risk"],
        }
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
    preds_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> dict[str, Any]:
    correct_test = (preds_test == y_test).astype(float)

    baseline_test = max_softmax_probability(proba_test)
    norms = fit_normalisers(proba_val)
    trust_test = weighted_trust_score(proba_test, norms, None, None, weights)

    baseline_val = max_softmax_probability(proba_val)
    trust_val = weighted_trust_score(proba_val, norms, None, None, weights)
    correct_val = (preds_val == y_val).astype(float) if (preds_val is not None and y_val is not None) else None

    results: dict[str, Any] = {}
    val_scores = {"raw_confidence": baseline_val, "trust_score": trust_val}
    for name, score in (("raw_confidence", baseline_test), ("trust_score", trust_test)):
        curve = risk_coverage_curve(score, correct_test)
        entry: dict[str, Any] = {
            "evaluation_scope": "retrospective_test_curve",
            "n_test": curve["n"],
            "n_unique_scores": curve["n_unique_scores"],
            "tie_aware": True,
            "aurc_convention": curve["aurc_convention"],
            "aurc": curve["aurc"],
            "full_coverage_risk": curve["full_coverage_risk"],
            f"risk_at_coverage_{target_coverage}": risk_at_coverage(curve, target_coverage),
            f"coverage_at_risk_{target_risk}": coverage_at_risk(curve, target_risk),
            "curve": _downsample(curve),
        }
        if correct_val is not None:
            cal = calibrate_acceptance_threshold(val_scores[name], correct_val, target_risk=target_risk)
            test_eval = evaluate_threshold_policy(
                score, correct_test, cal["threshold"], nominal_risk_target=target_risk
            )
            entry["validation_calibrated_policy"] = {
                "evaluation_scope": "validation_calibrated_threshold_on_untouched_test",
                "calibration": cal,
                "test": test_eval,
            }
        results[name] = entry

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
            proba_v, preds_v, y_v = d["proba"], d["preds"], d["y_true"]
        res = evaluate_policies(
            proba_t, preds_t, y_t, proba_v, weights, preds_val=preds_v, y_val=y_v
        )
        res = {"model": art["model"], "task": art["task"], "seed": art["seed"], "policies": res}
        results["models"].append(res)
        LOG.info(
            "%s/%s/seed%s tie-aware AURC raw=%.6f trust=%.6f improved=%s",
            art["model"], art["task"], art["seed"],
            res["policies"]["raw_confidence"]["aurc"],
            res["policies"]["trust_score"]["aurc"],
            res["policies"]["trust_improves_over_baseline"],
        )

    out = config.path("metrics_dir") / f"risk_coverage_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Risk-coverage metrics -> %s", out)
    return out
