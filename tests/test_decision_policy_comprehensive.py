"""Comprehensive tests for tie-aware risk-coverage, AURC, and validation-calibrated policies."""
from __future__ import annotations

import numpy as np
import pytest

from trust_def.decision_policy import (
    calibrate_acceptance_threshold,
    coverage_at_risk,
    evaluate_policies,
    evaluate_threshold_policy,
    risk_at_coverage,
    risk_coverage_curve,
)


def test_all_identical_confidence_scores():
    scores = np.full(10, 0.75)
    correct = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=float)  # err = 0.2
    curve = risk_coverage_curve(scores, correct)
    assert curve["n"] == 10
    assert curve["n_unique_scores"] == 1
    assert curve["coverage"] == [1.0]
    assert np.isclose(curve["selective_risk"][0], 0.2)
    # All-tied constant 0.2 risk across (0, 1] -> step AURC must equal 0.2
    assert np.isclose(curve["aurc"], 0.2)
    assert coverage_at_risk(curve, 0.10) == 0.0
    assert coverage_at_risk(curve, 0.25) == 1.0


def test_multiple_tied_groups_step_boundaries():
    # Group A: 4 @ 0.90 (all correct -> risk=0.0, cov=0.4)
    # Group B: 4 @ 0.80 (2 correct, 2 wrong -> cum 6/8, risk=0.25, cov=0.8)
    # Group C: 2 @ 0.50 (both correct -> cum 8/10, risk=0.20, cov=1.0)
    scores = np.array([0.80, 0.90, 0.50, 0.80, 0.90, 0.80, 0.90, 0.50, 0.80, 0.90])
    correct = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    curve = risk_coverage_curve(scores, correct)
    assert curve["n_unique_scores"] == 3
    assert np.allclose(curve["coverage"], [0.4, 0.8, 1.0])
    assert np.allclose(curve["selective_risk"], [0.0, 0.25, 0.20])
    assert np.allclose(curve["thresholds"], [0.90, 0.80, 0.50])
    expected_aurc = 0.4 * 0.0 + (0.8 - 0.4) * 0.25 + (1.0 - 0.8) * 0.20
    assert np.isclose(curve["aurc"], expected_aurc)
    assert risk_at_coverage(curve, 0.5) == 0.25


def test_ties_crossing_target_risk_boundary_never_split():
    # First 8 @ 0.95 all correct (risk 0.0, cov 0.8).
    # Next 2 @ 0.80: first is correct (9/10 would give 10% risk if split!), second is wrong (full block 1/10 = 10%, cov 1.0).
    # Test with target_risk = 0.05 where 2 wrong in tied block push block risk above 0.05.
    scores = np.array([0.95] * 8 + [0.80, 0.80])
    correct = np.array([1.0] * 8 + [1.0, 0.0])  # full 0.80 block has risk 1/10 = 0.10 > 0.05
    curve = risk_coverage_curve(scores, correct)
    assert coverage_at_risk(curve, 0.05) == 0.8
    cal = calibrate_acceptance_threshold(scores, correct, target_risk=0.05)
    assert cal["feasible"] is True
    assert cal["threshold"] == 0.95
    assert cal["val_coverage"] == 0.8
    assert cal["val_empirical_risk"] == 0.0


def test_perfect_classification():
    scores = np.array([0.9, 0.8, 0.7, 0.7])
    correct = np.ones(4)
    curve = risk_coverage_curve(scores, correct)
    assert curve["aurc"] == 0.0
    assert curve["full_coverage_risk"] == 0.0
    assert coverage_at_risk(curve, 0.01) == 1.0
    assert risk_at_coverage(curve, 0.8) == 0.0


def test_completely_incorrect_classification():
    scores = np.array([0.9, 0.8, 0.7, 0.7])
    correct = np.zeros(4)
    curve = risk_coverage_curve(scores, correct)
    assert curve["aurc"] == 1.0
    assert curve["full_coverage_risk"] == 1.0
    assert coverage_at_risk(curve, 0.01) == 0.0
    cal = calibrate_acceptance_threshold(scores, correct, target_risk=0.01)
    assert cal["feasible"] is False
    assert cal["val_coverage"] == 0.0
    assert cal["val_empirical_risk"] is None
    ev = evaluate_threshold_policy(scores, correct, cal["threshold"])
    assert ev["n_accepted"] == 0
    assert ev["n_deferred"] == 4
    assert ev["coverage"] == 0.0
    assert ev["empirical_risk"] is None
    assert ev["deferred_error_rate"] == 1.0


def test_empty_and_single_observations():
    empty = risk_coverage_curve(np.array([]), np.array([]))
    assert empty["n"] == 0
    assert empty["coverage"] == []
    assert np.isnan(empty["aurc"])
    assert coverage_at_risk(empty, 0.01) == 0.0
    cal_empty = calibrate_acceptance_threshold(np.array([]), np.array([]), target_risk=0.01)
    assert cal_empty["feasible"] is False
    assert cal_empty["val_coverage"] == 0.0

    single_ok = risk_coverage_curve(np.array([0.6]), np.array([1.0]))
    assert single_ok["coverage"] == [1.0]
    assert single_ok["selective_risk"] == [0.0]
    assert single_ok["aurc"] == 0.0

    single_err = risk_coverage_curve(np.array([0.6]), np.array([0.0]))
    assert single_err["aurc"] == 1.0
    assert coverage_at_risk(single_err, 0.01) == 0.0


def test_zero_accepted_observations_denominators():
    scores = np.array([0.4, 0.6, 0.8])
    correct = np.array([0.0, 1.0, 1.0])
    ev = evaluate_threshold_policy(scores, correct, threshold=0.95, nominal_risk_target=0.01)
    assert ev["n_total"] == 3
    assert ev["n_accepted"] == 0
    assert ev["n_deferred"] == 3
    assert ev["coverage"] == 0.0
    assert ev["deferred_rate"] == 1.0
    assert ev["empirical_risk"] is None
    assert np.isclose(ev["deferred_error_rate"], 1.0 / 3.0)


@pytest.mark.parametrize(
    "bad_scores,bad_corr",
    [
        (np.array([0.5, np.nan]), np.array([1.0, 1.0])),
        (np.array([0.5, np.inf]), np.array([1.0, 1.0])),
        (np.array([0.5, -np.inf]), np.array([1.0, 1.0])),
        (np.array([0.5, 0.6]), np.array([1.0, np.nan])),
        (np.array([0.5, 0.6]), np.array([1.0])),
        (np.array([0.5, 0.6]), np.array([1.0, 1.5])),
    ],
)
def test_invalid_numerical_values_raise(bad_scores, bad_corr):
    with pytest.raises(ValueError):
        risk_coverage_curve(bad_scores, bad_corr)
    with pytest.raises(ValueError):
        calibrate_acceptance_threshold(bad_scores, bad_corr)
    with pytest.raises(ValueError):
        evaluate_threshold_policy(bad_scores, bad_corr, threshold=0.5)


def test_evaluate_policies_separates_validation_and_retrospective_scopes():
    rng = np.random.default_rng(123)
    n_val, n_test = 200, 300
    # Construct separable confident vs uncertain probabilities
    p_val = np.tile([0.1, 0.9], (n_val, 1))
    p_val[:20] = [0.45, 0.55]
    y_val = np.ones(n_val, dtype=str)
    y_val[:10] = "0"  # half of low-conf are errors
    preds_val = np.where(p_val[:, 1] >= 0.5, "1", "0")

    p_test = np.tile([0.05, 0.95], (n_test, 1))
    p_test[:30] = [0.45, 0.55]
    y_test = np.ones(n_test, dtype=str)
    y_test[:15] = "0"
    preds_test = np.where(p_test[:, 1] >= 0.5, "1", "0")
    weights = {"w_confidence": 0.4, "w_uncertainty": 0.3, "w_drift": 0.15, "w_ood": 0.15}

    out = evaluate_policies(
        p_test, preds_test, y_test, p_val, weights,
        preds_val=preds_val, y_val=y_val, target_risk=0.01,
    )
    raw = out["raw_confidence"]
    assert raw["evaluation_scope"] == "retrospective_test_curve"
    assert raw["tie_aware"] is True
    vcal = raw["validation_calibrated_policy"]
    assert vcal["evaluation_scope"] == "validation_calibrated_threshold_on_untouched_test"
    assert vcal["calibration"]["feasible"] is True
    assert vcal["calibration"]["threshold"] == 0.9
    assert np.isclose(vcal["test"]["coverage"], 270 / 300)
    assert vcal["test"]["empirical_risk"] == 0.0
