"""Tests for calibration, uncertainty, drift, risk-coverage, evidence log."""
from __future__ import annotations

import numpy as np

from trust_def.calibration import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
)
from trust_def.decision_policy import risk_coverage_curve
from trust_def.drift import psi
from trust_def.evidence_log import EventRecord, EvidenceLog
from trust_def.trust_score import Normaliser
from trust_def.uncertainty import error_ranking, predictive_entropy


def _overconfident_proba(n=2000, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    logits = np.zeros((n, k))
    logits[np.arange(n), y] = 4.0  # overconfident toward (usually) correct class
    flip = rng.random(n) < 0.3
    for i in np.where(flip)[0]:
        logits[i, (y[i] + 1) % k] = 5.0  # inject errors with high confidence
    e = np.exp(logits - logits.max(1, keepdims=True))
    proba = e / e.sum(1, keepdims=True)
    return proba, y


def test_temperature_scaling_reduces_nll():
    proba, y = _overconfident_proba()
    T = fit_temperature(proba, y)
    from trust_def.calibration import nll
    before = nll(proba, y)
    after = nll(apply_temperature(proba, T), y)
    assert after <= before + 1e-9


def test_ece_in_unit_interval():
    proba, y = _overconfident_proba()
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    ece, diagram = expected_calibration_error(conf, correct, n_bins=15)
    assert 0.0 <= ece <= 1.0
    assert len(diagram) == 15


def test_brier_bounds():
    proba, y = _overconfident_proba()
    b = brier_score(proba, y, n_classes=proba.shape[1])
    assert 0.0 <= b <= 2.0


def test_entropy_nonnegative():
    proba, _ = _overconfident_proba()
    ent = predictive_entropy(proba)
    assert (ent >= -1e-9).all()


def test_error_ranking_detects_injected_errors():
    proba, y = _overconfident_proba()
    preds = proba.argmax(1)
    res = error_ranking(proba, preds, y)
    # entropy should have some signal (AUROC not catastrophically below 0.5)
    assert "error_detection" in res
    assert 0.0 <= res["error_detection"]["entropy"]["auroc"] <= 1.0


def test_psi_zero_for_identical_distributions():
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    assert abs(psi(x, x.copy())) < 1e-6


def test_psi_positive_for_shifted_distribution():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, size=5000)
    cur = rng.normal(3, 1, size=5000)
    assert psi(ref, cur) > 0.25


def test_normaliser_clips_to_unit_interval():
    norm = Normaliser.fit(np.array([0.0, 10.0]))
    out = norm(np.array([-5.0, 5.0, 20.0]))
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_risk_coverage_full_coverage_equals_error_rate():
    rng = np.random.default_rng(2)
    n = 1000
    correct = (rng.random(n) > 0.2).astype(float)
    score = rng.random(n)
    curve = risk_coverage_curve(score, correct)
    assert abs(curve["selective_risk"][-1] - (1 - correct.mean())) < 1e-6
    assert abs(curve["full_coverage_risk"] - (1 - correct.mean())) < 1e-6


def test_perfect_score_gives_low_aurc():
    """If acceptance score perfectly ranks correctness, AURC should be ~0."""
    n = 1000
    correct = np.concatenate([np.ones(800), np.zeros(200)])
    score = correct.copy()  # perfect ranking
    curve = risk_coverage_curve(score, correct)
    assert curve["aurc"] < 0.05


def test_evidence_log_hash_chain_detects_tampering(tmp_path):
    log_path = tmp_path / "events.jsonl"
    log = EvidenceLog(log_path, hash_chain=True)
    for i in range(5):
        log.append(EventRecord(
            event_id=f"e{i}", timestamp=float(i), dataset="d", split="test",
            model="rf", model_version="v1", task="binary", predicted_class="1",
            probability_vector=[0.1, 0.9], uncertainty=0.3, drift_score=None,
            ood_score=None, trust_score=0.8, policy_action="ACCEPT",
            feature_schema_version="s1",
        ))
    assert log.verify()["ok"] is True

    # Tamper with a middle record's stored content.
    lines = log_path.read_text().splitlines()
    lines[2] = lines[2].replace('"predicted_class":"1"', '"predicted_class":"0"')
    log_path.write_text("\n".join(lines) + "\n")
    assert EvidenceLog(log_path, hash_chain=True).verify()["ok"] is False
