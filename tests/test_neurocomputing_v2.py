"""Unit tests for TRUST-DEF Neurocomputing v2 modules (synthetic, CPU-fast)."""
from __future__ import annotations

import numpy as np
import pytest

from trust_def.attack_descriptions import TEMPLATES, descriptions_sha256, get_descriptions
from trust_def.calibration_ext import (
    adaptive_ece,
    apply_beta_calibration,
    apply_dirichlet_calibration,
    apply_isotonic,
    apply_temperature_logits,
    evaluate_all_calibrators,
    fit_beta_calibration,
    fit_dirichlet_calibration,
    fit_isotonic,
    fit_temperature_logits,
)
from trust_def.conformal import (
    apply_gate,
    conformal_aps_qhat,
    conformal_aps_sets,
    conformal_lac_sets,
    conformal_risk_control_threshold,
    mondrian_conformal_qhats,
    paired_delong_test,
    paired_mcnemar_test,
    select_val_threshold,
    split_conformal_lac_qhat,
    summarize_conformal_sets,
    three_stratum_bootstrap_auroc,
    tie_aware_risk_coverage,
)
from trust_def.ood_baselines import (
    DriftAwareGate,
    IsolationForestOOD,
    MahalanobisOOD,
    energy_score,
    evaluate_ood_separation,
)


def _synth_proba(n: int = 800, k: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    z = rng.normal(0.0, 0.5, size=(n, k))
    z[np.arange(n), y] += 3.0
    flip = rng.random(n) < 0.25
    for i in np.where(flip)[0]:
        z[i, (y[i] + 1) % k] += 4.0
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True), y


def test_extended_calibration_binary_and_multiclass():
    p_bin, y_bin = _synth_proba(n=600, k=2, seed=1)
    T = fit_temperature_logits(p_bin[:300], y_bin[:300])
    assert 0.05 <= T <= 50.0
    pt = apply_temperature_logits(p_bin[300:], T)
    assert np.allclose(pt.sum(axis=1), 1.0)

    iso = fit_isotonic(p_bin[:300], y_bin[:300])
    assert np.allclose(apply_isotonic(p_bin[300:], iso).sum(axis=1), 1.0)

    bp = fit_beta_calibration(p_bin[:300], y_bin[:300])
    assert np.allclose(apply_beta_calibration(p_bin[300:], bp).sum(axis=1), 1.0)

    res_bin = evaluate_all_calibrators(
        ["0", "1"], p_bin[:300], y_bin[:300].astype(str), p_bin[300:], y_bin[300:].astype(str)
    )
    assert {"uncalibrated", "temperature", "isotonic", "beta"} == set(res_bin["methods"].keys())
    assert 0.0 <= adaptive_ece(p_bin.max(1), (p_bin.argmax(1) == y_bin).astype(float)) <= 1.0

    p_mc, y_mc = _synth_proba(n=600, k=4, seed=2)
    W, b = fit_dirichlet_calibration(p_mc[:300], y_mc[:300], max_iter=50)
    assert np.allclose(apply_dirichlet_calibration(p_mc[300:], W, b).sum(axis=1), 1.0)
    res_mc = evaluate_all_calibrators(
        ["a", "b", "c", "d"],
        p_mc[:300], np.array(["a", "b", "c", "d"])[y_mc[:300]],
        p_mc[300:], np.array(["a", "b", "c", "d"])[y_mc[300:]],
    )
    assert "dirichlet" in res_mc["methods"]


def test_tie_aware_gating_respects_complete_blocks():
    # Tie plateau of 5 items where 4 are correct & 1 is wrong (20% error).
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5])
    correct = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    curve = tie_aware_risk_coverage(scores, correct)
    assert len(curve["thresholds"]) == 2
    assert curve["block_sizes"] == [5, 2]
    # Target 1% risk cannot be satisfied by the 20%-error top plateau -> safe fallback 1.01.
    sel = select_val_threshold(scores, correct, target_risk=0.01)
    assert sel["full_abstention"] is True
    assert sel["tau_val"] == 1.01
    gate = apply_gate(scores, correct, sel["tau_val"])
    assert gate["coverage"] == 0.0

    # Shuffling tied entries must produce identical AURC.
    perm = np.array([4, 0, 2, 1, 3, 6, 5])
    assert abs(tie_aware_risk_coverage(scores[perm], correct[perm])["aurc"] - curve["aurc"]) < 1e-12


def test_conformal_sets_and_crc():
    p, y = _synth_proba(n=1000, k=4, seed=3)
    p_cal, y_cal, p_te, y_te = p[:500], y[:500], p[500:], y[500:]
    q_lac = split_conformal_lac_qhat(p_cal, y_cal, alpha=0.10)
    lac = summarize_conformal_sets(conformal_lac_sets(p_te, q_lac), y_te)
    assert lac["empirical_coverage"] >= 0.80

    q_mon = mondrian_conformal_qhats(p_cal, y_cal, n_classes=4, alpha=0.10)
    assert q_mon.shape == (4,)

    q_aps = conformal_aps_qhat(p_cal, y_cal, alpha=0.10)
    aps = summarize_conformal_sets(conformal_aps_sets(p_te, q_aps), y_te)
    assert aps["empirical_coverage"] >= 0.80

    corr = (p_cal.argmax(1) == y_cal).astype(float)
    crc = conformal_risk_control_threshold(p_cal.max(1), corr, alpha=0.05)
    assert "lambda_hat" in crc


def test_delong_mcnemar_and_three_stratum_bootstrap():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(4)
    y = np.array([0] * 150 + [1] * 150)
    s_good = np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(2.0, 1.0, 150)])
    s_bad = rng.normal(0.0, 1.0, 300)
    dl = paired_delong_test(y, s_good, s_bad)
    assert dl["auroc_a"] > dl["auroc_b"]
    assert dl["p_value"] < 0.01

    mc = paired_mcnemar_test(np.array([True] * 20 + [False] * 10), np.array([True] * 10 + [False] * 20))
    assert 0.0 <= mc["p_value"] <= 1.0

    # Algorithm 3 must match sklearn AUROC to < 1e-12.
    sk = rng.normal(0.0, 1.0, 200)
    su = rng.normal(1.8, 1.0, 120)
    gk = rng.integers(0, 10, 200)
    gu = rng.integers(8, 18, 120)  # intentionally includes shared groups 8, 9
    res = three_stratum_bootstrap_auroc(sk, gk, su, gu, n_boot=50, seed=7)
    ref = roc_auc_score(np.concatenate([np.zeros(200), np.ones(120)]), np.concatenate([sk, su]))
    assert abs(res["auroc"] - ref) < 1e-12
    assert res["strata_pair_counts"]["shared"] >= 1
    assert res["ci_95"][0] <= res["auroc"] <= res["ci_95"][1]


def test_ood_baselines_and_drift_aware_gate():
    rng = np.random.default_rng(5)
    X_in = rng.normal(0.0, 1.0, size=(600, 8))
    y_in = rng.integers(0, 2, size=600)
    X_ood = rng.normal(4.0, 1.0, size=(200, 8))

    maha = MahalanobisOOD.fit(X_in, y_in)
    s_in = maha.score(X_in[:200])
    s_oo = maha.score(X_ood)
    sep = evaluate_ood_separation(s_in, s_oo, maha.score(X_in[200:400]))
    assert sep["auroc"] > 0.99

    iso = IsolationForestOOD.fit(X_in, n_estimators=50, seed=5)
    sep_iso = evaluate_ood_separation(iso.score(X_in[:200]), iso.score(X_ood), iso.score(X_in[200:400]))
    assert sep_iso["auroc"] > 0.95

    e_lo = energy_score(np.array([[10.0, 0.0]]))
    e_hi = energy_score(np.array([[0.1, 0.0]]))
    assert e_hi[0] > e_lo[0]

    # Drift-aware gate should catch confident-but-OOD samples that MSP alone misses.
    gate = DriftAwareGate.fit(
        msp_val=np.full(100, 0.95),
        correct_val=np.ones(100),
        ood_val=s_in[:100],
        target_risk=0.01,
        ood_fpr=0.05,
    )
    res = gate.evaluate(msp=np.full(200, 0.99), ood=s_oo, correct=np.zeros(200))
    assert res["defer_by_ood_rescued"] > 0.90


def test_attack_descriptions_and_provenance():
    ton = ["Benign", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
    unsw = ["Benign", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"]
    for tpl in TEMPLATES:
        assert len(get_descriptions("NF-ToN-IoT-v2", ton, template=tpl)) == 10
        assert len(get_descriptions("NF-UNSW-NB15-v2", unsw, template=tpl)) == 10
    h1 = descriptions_sha256()
    assert len(h1) == 64 and h1 == descriptions_sha256()


def test_neural_ft_transformer_evidential_and_flow_text():
    torch = pytest.importorskip("torch")
    from trust_def.flow_text_clip import (
        FlowTextConfig,
        encode_texts_hash,
        evaluate_prompt_sensitivity,
        train_flow_text,
    )
    from trust_def.train_neural import (
        NeuralTrainConfig,
        deep_ensemble_uncertainty,
        predict_neural,
        train_ft_transformer,
    )

    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(240, 12)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    X[y == 1, 1] += 2.0

    # Standard FT-Transformer + Evidential FT-Transformer smoke train.
    cfg_std = NeuralTrainConfig(d_token=16, n_heads=2, n_layers=1, batch_size=64, epochs=2, device="cpu")
    m1, _ = train_ft_transformer(X[:160], y[:160], X[160:200], y[160:200], 2, cfg_std, seed=42)
    out1 = predict_neural(m1, X[200:], device=torch.device("cpu"))
    assert out1["proba"].shape == (40, 2) and out1["logits"].shape == (40, 2)

    cfg_ev = NeuralTrainConfig(d_token=16, n_heads=2, n_layers=1, batch_size=64, epochs=2, evidential=True, device="cpu")
    m2, _ = train_ft_transformer(X[:160], y[:160], X[160:200], y[160:200], 2, cfg_ev, seed=13)
    out2 = predict_neural(m2, X[200:], device=torch.device("cpu"))
    assert "vacuity" in out2 and ((out2["vacuity"] > 0) & (out2["vacuity"] <= 1.0001)).all()

    ens = deep_ensemble_uncertainty([out1["proba"], out2["proba"]])
    assert (ens["epistemic_mi"] >= -1e-9).all()

    # Flow-Text CLIP + LearnedPrototypeControl + 3-template sensitivity.
    known_cls = ["Benign", "ddos", "scanning"]
    unk_cls = ["dos", "injection"]
    y_mc = rng.integers(0, 3, size=240)
    emb_k = encode_texts_hash(get_descriptions("NF-ToN-IoT-v2", known_cls), dim=32)
    fcfg = FlowTextConfig(d_token=16, n_heads=2, n_layers=1, proj_dim=16, batch_size=64, epochs=2, device="cpu")
    clip_m, _ = train_flow_text(X[:160], y_mc[:160], X[160:200], y_mc[160:200], emb_k, fcfg, seed=42)
    sens = evaluate_prompt_sensitivity(
        clip_m,
        X[200:], np.array(known_cls)[y_mc[200:]],
        X[:40], np.array(["dos"] * 20 + ["injection"] * 20),
        known_cls, unk_cls, "NF-ToN-IoT-v2",
        lambda ts: encode_texts_hash(ts, dim=32),
        device=torch.device("cpu"),
    )
    assert set(sens["templates"].keys()) == set(TEMPLATES)
    assert 0.0 <= sens["ood_auroc_mean"] <= 1.0

    ctrl_m, _ = train_flow_text(
        X[:160], y_mc[:160], X[160:200], y_mc[160:200], emb_k, fcfg, seed=42, use_learned_prototypes=True
    )
    assert ctrl_m.use_learned_prototypes is True


def test_approach_a_zero_host_pair_overlap(config, synthetic_df):
    from trust_def.config_loader import Config
    from trust_def.splitting import make_splits

    raw = dict(config.raw)
    raw["unknown_attack"] = {
        **config.raw["unknown_attack"],
        "overlap_policy": "exclude_conflicting_known_flows",
    }
    cfg_a = Config(raw, source_path=config.source_path)
    splits = make_splits(cfg_a, df=synthetic_df)
    assert splits["overlap_policy"] == "exclude_conflicting_known_flows"

    # Exact row conservation across all 6 partitions.
    all_parts = ("train", "calibration", "validation", "test", "unknown_holdout", "excluded_overlap")
    assert sum(len(splits[p]) for p in all_parts) == len(synthetic_df)

    # Zero host-pair overlap between unknown_holdout and every known split.
    keys = synthetic_df["IPV4_SRC_ADDR"].astype(str) + "|" + synthetic_df["IPV4_DST_ADDR"].astype(str)
    unk_pairs = set(keys.iloc[splits["unknown_holdout"]].tolist())
    for p in ("train", "calibration", "validation", "test"):
        assert len(unk_pairs & set(keys.iloc[splits[p]].tolist())) == 0
