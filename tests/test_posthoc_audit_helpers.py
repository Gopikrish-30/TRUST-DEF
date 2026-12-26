"""Unit tests for tie-safe validation thresholds and stratified host-pair bootstrap."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _load_audit_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "posthoc_windows_audit.py"
    spec = importlib.util.spec_from_file_location("posthoc_windows_audit", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_tie_safe_validation_threshold_rejects_violating_tie_block():
    mod = _load_audit_module()
    # Two highest points are correct (MSP=0.95), then a 5-point tied block at MSP=0.80
    # whose 1st point is correct (cum risk at idx 2 = 0/3 = 0.0 <= 0.10) but remaining
    # 4 points in the tie block are wrong (full block risk under MSP >= 0.80 is 4/7 = 57.1%).
    msp_val = np.array([0.95, 0.95, 0.80, 0.80, 0.80, 0.80, 0.80, 0.50])
    corr_val = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    msp_test = np.array([0.95, 0.80, 0.80, 0.50])
    corr_test = np.array([1.0, 0.0, 0.0, 1.0])

    res = mod._tie_safe_validation_1pct_risk(
        msp_val, corr_val, msp_test, corr_test, risk_bound=0.10
    )
    assert res["rank_tau_val_msp"] == 0.80
    assert res["n_val_ties_at_rank_tau"] == 5
    assert res["tie_violates_1pct_risk"] is True
    assert res["val_risk_at_rank_tau_ge"] > 0.10
    # Tie-safe step moves to 0.95 where full MSP >= 0.95 block risk <= 0.10
    assert res["tie_safe_tau_val_msp"] == 0.95
    assert res["tie_safe_val_risk"] == 0.0
    assert res["tie_safe_val_coverage"] == 0.25
    assert res["tie_safe_test_coverage"] == 0.25
    assert res["tie_safe_test_risk"] == 0.0


def test_tie_safe_validation_threshold_falls_back_to_full_abstention():
    mod = _load_audit_module()
    msp_val = np.array([0.90, 0.90, 0.90])
    corr_val = np.array([1.0, 0.0, 0.0])
    res = mod._tie_safe_validation_1pct_risk(
        msp_val, corr_val, msp_val, corr_val, risk_bound=0.01
    )
    assert res["tie_safe_tau_val_msp"] == 1.01
    assert res["tie_safe_val_coverage"] == 0.0
    assert res["tie_safe_val_risk"] is None
    assert res["tie_safe_test_coverage"] == 0.0
    assert res["tie_safe_test_risk"] is None


def test_exact_weighted_aurocs_matches_sklearn_with_ties():
    mod = _load_audit_module()
    rng = np.random.default_rng(7)
    s_known = np.array([0.1, 0.2, 0.2, 0.5, 0.7, 0.9])
    s_unk = np.array([0.2, 0.5, 0.8, 0.9])
    inv_k = np.array([0, 0, 1, 2, 2, 3])
    inv_u = np.array([0, 2, 4, 4])
    weights_mat = rng.integers(0, 4, size=(5, 12)).astype(np.float64)
    weights_mat[:, 0] = 1.0  # unweighted check

    aucs = mod._exact_weighted_aurocs_from_weights(s_known, s_unk, inv_k, inv_u, weights_mat)
    y = np.r_[np.zeros(len(s_known)), np.ones(len(s_unk))]
    s = np.r_[s_known, s_unk]
    inv = np.r_[inv_k, inv_u]
    for b in range(weights_mat.shape[1]):
        w_obs = weights_mat[:, b][inv]
        if w_obs[: len(s_known)].sum() == 0 or w_obs[len(s_known) :].sum() == 0:
            assert np.isnan(aucs[b])
        else:
            ref = roc_auc_score(y, s, sample_weight=w_obs)
            assert abs(aucs[b] - ref) < 1e-12


def test_stratified_bootstrap_preserves_strata_counts_and_shared_weights(monkeypatch):
    mod = _load_audit_module()
    # Groups: 10, 11 shared (in both known & unk), 20..22 known-only, 30..31 unk-only
    gk = np.array([10, 11, 20, 21, 22])
    gu = np.array([10, 11, 30, 31])
    ek = np.array([0.1, 0.15, 0.2, 0.3, 0.4])
    eu = np.array([0.6, 0.65, 0.7, 0.8])

    captured: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    orig_exact = mod._exact_weighted_aurocs_from_weights

    def _spy_exact(s_k, s_u, inv_k, inv_u, weights_mat):
        captured.append((inv_k.copy(), inv_u.copy(), weights_mat.copy()))
        return orig_exact(s_k, s_u, inv_k, inv_u, weights_mat)

    monkeypatch.setattr(mod, "_exact_weighted_aurocs_from_weights", _spy_exact)

    res = mod._stratified_group_bootstrap_unknown(
        gk, ek, ek, 0.35, 0.35, gu, eu, eu,
        methodology="three_stratum_test", n_boot=25, seed=42,
    )
    assert res["auroc_method"] == "exact_tie_aware_mann_whitney_unquantized"
    assert res["strata"] == {
        "n_shared_groups": 2,
        "n_known_only_groups": 3,
        "n_unknown_only_groups": 2,
    }
    assert res["n_known_groups"] == 5
    assert res["n_unknown_groups"] == 4
    assert res["n_union_groups"] == 7

    # Inspect the actual bootstrap weight matrix W and mapped shared-pair indices
    assert len(captured) == 2
    inv_k, inv_u, W = captured[0]
    assert W.shape == (7, 25)
    # Shared groups (10, 11) map to indices 0, 1 in BOTH known and unknown lookups,
    # ensuring identical resampling weights across known and unknown observations.
    assert np.array_equal(inv_k[:2], [0, 1])
    assert np.array_equal(inv_u[:2], [0, 1])
    assert np.array_equal(W[inv_k[:2], :], W[inv_u[:2], :])
    # Verify non-trivial coupling and exact stratum cluster counts per replicate
    assert (W[:2, :].max(axis=0) == 2).any()  # shared weights vary across replicates
    assert np.all(W[:2, :].sum(axis=0) == 2)
    assert np.all(W[2:5, :].sum(axis=0) == 3)
    assert np.all(W[5:, :].sum(axis=0) == 2)
    # Deterministic sanity: unknown strictly > known here -> AUROC = 1.0 across all replicates
    assert res["unknown_auroc_entropy"]["boot_mean"] == 1.0
    assert res["unknown_auroc_entropy"]["ci95_lo"] == 1.0
    assert res["unknown_auroc_entropy"]["ci95_hi"] == 1.0
