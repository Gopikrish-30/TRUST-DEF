"""Unit tests for Path B methods: QP-ZOP splitting and CE-CRC / SW-CE-CRC."""
from __future__ import annotations

import numpy as np

from trust_def.ce_crc import (
    compute_pair_losses,
    estimate_pair_shift_weights,
    evaluate_pair_risk,
    fit_ce_crc,
    verify_exchangeability_trials,
)
from trust_def.qp_split import qp_zop_split


def test_qp_zop_zero_overlap_and_rare_coverage():
    rng = np.random.default_rng(7)
    rows_p, rows_y = [], []
    # Shared holdout pair with known class (must be excluded!).
    for _ in range(10):
        rows_p.append("SHARED_PAIR")
        rows_y.append("dos")
        rows_p.append("SHARED_PAIR")
        rows_y.append("Benign")
    # 12 isolated rare pairs (must appear across ALL 4 splits!).
    for i in range(12):
        for _ in range(3):
            rows_p.append(f"RARE_{i}")
            rows_y.append("rare")
    # 60 isolated benign/scan pairs.
    for i in range(60):
        c = "Benign" if i % 2 == 0 else "scan"
        for _ in range(5):
            rows_p.append(f"MAJ_{i}")
            rows_y.append(c)

    res = qp_zop_split(np.array(rows_p), np.array(rows_y), holdout_classes={"dos"}, seed=42)
    assert res.stats["zero_overlap_verified"] is True
    assert res.stats["excluded_overlap_rows"] == 10
    assert res.stats["unknown_holdout_rows"] == 10
    assert res.stats["feasibility"]["rare"]["feasible_all_splits"] is True
    # Every single split MUST contain rare rows!
    for p in ("train", "calibration", "validation", "test"):
        assert res.stats["per_class_support"]["rare"][p] >= 3


def test_qp_zop_flags_infeasible_class():
    pairs = np.array(["P1", "P1", "P2", "P3", "P4", "P5", "U1"])
    labels = np.array(["tiny", "tiny", "Benign", "Benign", "Benign", "Benign", "dos"])
    res = qp_zop_split(pairs, labels, holdout_classes={"dos"}, seed=0)
    assert res.stats["feasibility"]["tiny"]["feasible_all_splits"] is False


def test_ce_crc_controls_cluster_risk_empirically():
    rng = np.random.default_rng(123)
    # 200 host pairs: 20 whale pairs have 500 correlated error flows each (breaks naive Flow-CRC!).
    scores, corr, pairs = [], [], []
    for g in range(200):
        is_whale_bad = g < 15
        n_rows = 400 if is_whale_bad else 20
        for _ in range(n_rows):
            if is_whale_bad:
                scores.append(rng.uniform(0.60, 0.99))
                corr.append(0.0 if rng.random() < 0.30 else 1.0)
            else:
                scores.append(rng.uniform(0.75, 0.995))
                corr.append(0.0 if rng.random() < 0.005 else 1.0)
            pairs.append(f"G{g}")
    s_a, c_a, p_a = np.array(scores), np.array(corr), np.array(pairs)
    out = verify_exchangeability_trials(s_a, c_a, p_a, alpha=0.05, n_trials=60, seed=42)
    # CE-CRC MUST control expected host-pair risk <= alpha (up to small Monte Carlo noise).
    assert out["ce_crc"]["mean_pair_risk"] <= 0.055


def test_ce_crc_monotone_and_shift_weights():
    rng = np.random.default_rng(9)
    s = rng.uniform(0.5, 1.0, size=200)
    c = (s > 0.65).astype(float)
    p = np.array([f"P{i // 10}" for i in range(200)])
    lams = np.linspace(0.5, 1.0, 20)
    _, losses, _ = compute_pair_losses(s, c, p, lams)
    # Monotone non-increasing in lambda!
    assert np.all(np.diff(losses, axis=1) <= 1e-12)
    fit = fit_ce_crc(s, c, p, alpha=0.05)
    assert 0.0 <= fit["lambda_hat"] <= 1.01
    ev = evaluate_pair_risk(s, c, p, fit["lambda_hat"])
    assert "pair_uncond_risk_mean" in ev
    X_cal = rng.normal(0.0, 1.0, size=(200, 4))
    X_tgt = rng.normal(1.5, 1.0, size=(200, 4))
    p_tgt = np.array([f"T{i // 10}" for i in range(200)])
    w = estimate_pair_shift_weights(X_cal, p, X_tgt, p_tgt)
    assert len(w) == 20
    assert np.all((w >= 0.2) & (w <= 5.0))
