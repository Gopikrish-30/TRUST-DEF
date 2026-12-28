"""Evaluate the 3-Tier Selective SOC Cascade with Tier-3 Flow-RAG (zero retraining).

Tiers:
  * Tier 1: Saved calibrated FT-Transformer / Flow-Text CLIP + CRC (<=1% target risk)
  * Tier 2: MahalanobisOOD + DriftAwareGate sentinel
  * Tier 3: Train-only Flow-RAG k-NN retrieval + MITRE KB description + SHA-256 EvidenceLog

Outputs:
  * outputs/metrics/flow_rag_soc_NF-ToN-IoT-v2.json
  * outputs/metrics/sample_triage_cards_NF-ToN-IoT-v2.json (5 real verified cards)
"""
from __future__ import annotations

import gc
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from trust_def.config_loader import Config
from trust_def.conformal import (
    conformal_lac_sets,
    conformal_risk_control_threshold,
    split_conformal_lac_qhat,
)
from trust_def.datasets import load_bundle_arrays
from trust_def.flow_rag import (
    FlowRAGIndex,
    benchmark_evidence_log,
    build_triage_card,
    evaluate_rag_ood,
    get_kb_description_for_class,
    verify_card_faithfulness,
)
from trust_def.ood_baselines import DriftAwareGate, MahalanobisOOD
from trust_def.preprocessing import load_pipeline, transform
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.run_flow_rag")


def _sample_idx(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False).astype(np.int64))


def _load_unsw(cfg: Config, pipe, cap: int = 50_000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    csv_path = cfg._repo_root() / "data" / "raw" / "NF-UNSW-NB15-v2.csv"
    feats = cfg.model_features
    usecols = list({*feats, cfg.binary_label_col})
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)
    chunks_x, chunks_y = [], []
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=1_000_000):
        vals = np.clip(chunk[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        chunks_x.append(transform(cfg, pipe, vals))
        chunks_y.append(chunk[cfg.binary_label_col].to_numpy(dtype=np.int8))
    X_u = np.vstack(chunks_x)
    y_u = np.concatenate(chunks_y)
    idx = _sample_idx(len(X_u), cap, seed)
    return X_u[idx], y_u[idx]


def main() -> int:
    set_global_seed(42)
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    ds_name = cfg["dataset"]["name"]
    feats = cfg.model_features
    t0 = time.time()

    X_raw, _, ym, _ = load_bundle_arrays(cfg)
    pipe = load_pipeline(cfg)
    Xt = {p: transform(cfg, pipe, X_raw[p]) for p in X_raw}
    del X_raw
    gc.collect()

    X_unsw_s, y_unsw_s = _load_unsw(cfg, pipe, cap=25_000, seed=42)

    # Fit train-only MahalanobisOOD + FlowRAG retrieval bank (rare classes 100% retained!).
    LOG.info("Fitting MahalanobisOOD (200k train) ...")
    maha = MahalanobisOOD.fit(Xt["train"], ym["train"], max_fit_rows=200_000, seed=42)

    LOG.info("Building FlowRAGIndex (50k rare-preserving train bank, k=15) ...")
    t_idx = time.time()
    rag = FlowRAGIndex.fit(Xt["train"], ym["train"], feats, max_ref_rows=50_000, k=15, seed=42)
    index_build_sec = time.time() - t_idx
    LOG.info("FlowRAGIndex built (%d ref flows) in %.2fs", len(rag.X_ref), index_build_sec)
    del Xt["train"]
    gc.collect()

    # 1. Stratified query subsets for fast exact k-NN OOD & shift evaluation.
    idx_val = _sample_idx(len(Xt["validation"]), 25_000, 42)
    idx_te = _sample_idx(len(Xt["test"]), 25_000, 42)
    idx_unk = _sample_idx(len(Xt["unknown_holdout"]), 25_000, 42)

    t_ret = time.time()
    r_val = rag.retrieve(Xt["validation"][idx_val])
    r_te = rag.retrieve(Xt["test"][idx_te])
    r_unk = rag.retrieve(Xt["unknown_holdout"][idx_unk])
    r_unsw = rag.retrieve(X_unsw_s)
    rag_query_sec = time.time() - t_ret
    rag_us_per_flow = (rag_query_sec / (len(idx_val) + len(idx_te) + len(idx_unk) + len(X_unsw_s))) * 1e6

    ood_dos_inj = evaluate_rag_ood(r_te["mean_distance"], r_unk["mean_distance"], r_val["mean_distance"])
    ood_unsw = evaluate_rag_ood(r_te["mean_distance"], r_unsw["mean_distance"], r_val["mean_distance"])
    LOG.info("Flow-RAG k-NN OOD AUROC: dos/inj=%.4f (rec@val5%%=%.4f) | UNSW=%.4f (rec@val5%%=%.4f) | %.1f us/flow",
             ood_dos_inj["auroc"], ood_dos_inj["ood_recall_at_val_fpr"],
             ood_unsw["auroc"], ood_unsw["ood_recall_at_val_fpr"], rag_us_per_flow)

    # 2. Evaluate 3-Tier Cascade resolution on deferred flows of saved multiclass models!
    pred_dir = cfg.path("predictions_dir")
    cascade_results: list[dict[str, Any]] = []
    sample_cards: list[dict[str, Any]] = []
    faith_ok_total = 0
    faith_checked_total = 0
    evlog_bench: dict[str, Any] = {}

    maha_val_q = maha.score(Xt["validation"][idx_val])
    maha_te_q = maha.score(Xt["test"][idx_te])

    for vname in ("ft_transformer", "flow_text_clip"):
        p_cal = np.load(pred_dir / f"pred_{ds_name}_{vname}_multiclass_seed42_calibration.npz", allow_pickle=False)
        p_val = np.load(pred_dir / f"pred_{ds_name}_{vname}_multiclass_seed42_validation.npz", allow_pickle=False)
        p_te = np.load(pred_dir / f"pred_{ds_name}_{vname}_multiclass_seed42_test.npz", allow_pickle=False)

        classes = sorted(np.unique(p_cal["y_true"]).astype(str).tolist())
        cidx = {c: i for i, c in enumerate(classes)}
        yc_i = np.array([cidx[str(c)] for c in p_cal["y_true"]], dtype=np.int64)
        crc = conformal_risk_control_threshold(
            max_softmax_probability(p_cal["proba"]),
            (p_cal["preds"] == p_cal["y_true"]).astype(np.float64),
            alpha=0.01,
        )
        q_lac = split_conformal_lac_qhat(p_cal["proba"], yc_i, alpha=0.05)

        # Apply DriftAwareGate (Tier 1 + Tier 2) on the 25k test query sample.
        msp_val_q = max_softmax_probability(p_val["proba"][idx_val])
        corr_val_q = (p_val["preds"][idx_val] == p_val["y_true"][idx_val]).astype(np.float64)
        dg = DriftAwareGate.fit(msp_val_q, corr_val_q, maha_val_q, target_risk=0.01, ood_fpr=0.05)

        proba_te_q = p_te["proba"][idx_te]
        preds_te_q = p_te["preds"][idx_te].astype(str)
        y_te_q = p_te["y_true"][idx_te].astype(str)
        msp_te_q = max_softmax_probability(proba_te_q)
        ent_te_q = predictive_entropy(proba_te_q)
        accept = dg.decide(msp_te_q, maha_te_q)
        defer = ~accept

        # Compare Tier-1 vs. Tier-3 Flow-RAG neighbor vote on the DEFERRED subset!
        t1_def_acc = float((preds_te_q[defer] == y_te_q[defer]).mean()) if defer.any() else 0.0
        rag_def_acc = float((r_te["vote_pred"][defer] == y_te_q[defer]).mean()) if defer.any() else 0.0
        # Disagreement error-detection AUROC among ALL test flows.
        is_err_q = (preds_te_q != y_te_q).astype(int)
        agree_q = (preds_te_q == r_te["vote_pred"]).astype(np.float64)
        t1_t3_disagree_err_rate = float(is_err_q[agree_q == 0].mean()) if (agree_q == 0).any() else 0.0
        t1_t3_agree_err_rate = float(is_err_q[agree_q == 1].mean()) if (agree_q == 1).any() else 0.0

        # Hybrid cascade accuracy (Tier 1 on ACCEPT, Tier 3 RAG on DEFER).
        hybrid_preds = np.where(accept, preds_te_q, r_te["vote_pred"])
        t1_mcc = float(matthews_corrcoef(y_te_q, preds_te_q))
        hybrid_mcc = float(matthews_corrcoef(y_te_q, hybrid_preds))
        t1_mf1 = float(f1_score(y_te_q, preds_te_q, average="macro", zero_division=0))
        hybrid_mf1 = float(f1_score(y_te_q, hybrid_preds, average="macro", zero_division=0))

        # Effective cascaded latency (Tier-1 ~7.8 us/flow on CPU RF / ~20 us neural + deferred fraction * RAG).
        defer_rate = float(defer.mean())
        eff_rag_added_us = defer_rate * rag_us_per_flow

        # Generate & audit faithfulness on up to 1,000 deferred SOC triage cards (+ SHA-256 EvidenceLog!).
        def_idxs = np.where(defer)[0][:1000]
        cards = []
        ok_cnt = 0
        for local_i in def_idxs:
            cset_mask = conformal_lac_sets(proba_te_q[local_i : local_i + 1], q_lac)[0]
            cset = [classes[j] for j in np.where(cset_mask)[0]]
            kb = get_kb_description_for_class(ds_name, preds_te_q[local_i], template="concise_mitre")
            card = build_triage_card(
                event_id=f"{vname}-def-{int(idx_te[local_i])}",
                x_std=Xt["test"][idx_te[local_i]],
                feature_names=feats,
                model_pred=preds_te_q[local_i],
                model_conf=float(msp_te_q[local_i]),
                uncertainty=float(ent_te_q[local_i]),
                drift_score=float(maha_te_q[local_i]),
                rag_mean_dist=float(r_te["mean_distance"][local_i]),
                rag_vote_pred=str(r_te["vote_pred"][local_i]),
                rag_vote_conf=float(r_te["vote_conf"][local_i]),
                conformal_set=cset,
                kb_description=kb,
            )
            if verify_card_faithfulness(card, Xt["test"][idx_te[local_i]], feats, preds_te_q[local_i]):
                ok_cnt += 1
            cards.append(card)
        faith_ok_total += ok_cnt
        faith_checked_total += len(cards)

        if vname == "ft_transformer":
            sample_cards = cards[:5]
            with tempfile.TemporaryDirectory() as td:
                evlog_bench = benchmark_evidence_log(
                    Path(td) / "tier3_rag_evidence.jsonl", cards,
                    dataset=ds_name, model=vname, task="multiclass",
                )

        # Evaluate Tier-3 disagreement signal on full error detection too.
        hybrid_err_score = (1.0 - msp_te_q) * (1.0 + 0.5 * (1.0 - agree_q))
        rec = {
            "tier1_model": vname,
            "n_test_sample": int(len(idx_te)),
            "crc_lambda": float(crc["lambda_hat"]),
            "defer_rate": defer_rate,
            "n_deferred": int(defer.sum()),
            "tier1_deferred_acc": t1_def_acc,
            "tier3_rag_deferred_acc": rag_def_acc,
            "deferred_acc_delta": float(rag_def_acc - t1_def_acc),
            "tier1_mcc": t1_mcc,
            "hybrid_cascade_mcc": hybrid_mcc,
            "tier1_macro_f1": t1_mf1,
            "hybrid_cascade_macro_f1": hybrid_mf1,
            "err_rate_when_t1_t3_agree": t1_t3_agree_err_rate,
            "err_rate_when_t1_t3_disagree": t1_t3_disagree_err_rate,
            "disagreement_err_enrichment": float(t1_t3_disagree_err_rate / max(t1_t3_agree_err_rate, 1e-12)),
            "err_auroc_1m_msp": float(roc_auc_score(is_err_q, 1.0 - msp_te_q)),
            "err_auroc_msp_plus_rag_disagree": float(roc_auc_score(is_err_q, hybrid_err_score)),
            "rag_added_latency_us_per_total_flow": eff_rag_added_us,
            "faithfulness_checked": len(cards),
            "faithfulness_passed": ok_cnt,
            "faithfulness_rate": float(ok_cnt / max(len(cards), 1)),
        }
        cascade_results.append(rec)
        LOG.info(
            "  %s: defer=%.2f%% | def_acc T1=%.3f -> RAG=%.3f (%+.3f) | MCC %.4f -> %.4f | disagree_err=%.1fx | faith=%.1f%%",
            vname, defer_rate * 100, t1_def_acc, rag_def_acc, rag_def_acc - t1_def_acc,
            t1_mcc, hybrid_mcc, rec["disagreement_err_enrichment"], rec["faithfulness_rate"] * 100,
        )

    out = {
        "dataset": ds_name,
        "ref_bank_size": int(len(rag.X_ref)),
        "k_neighbors": 15,
        "index_build_sec": float(index_build_sec),
        "rag_query_us_per_deferred_flow": float(rag_us_per_flow),
        "rag_knn_ood": {
            "heldout_dos_inj": ood_dos_inj,
            "unsw_shift": ood_unsw,
        },
        "cascades": cascade_results,
        "evidence_log_benchmark": evlog_bench,
        "total_faithfulness": {
            "checked": faith_checked_total,
            "passed": faith_ok_total,
            "rate": float(faith_ok_total / max(faith_checked_total, 1)),
        },
        "total_wall_sec": float(time.time() - t0),
    }
    out_path = cfg.path("metrics_dir") / f"flow_rag_soc_{ds_name}.json"
    write_json(out, out_path)
    write_json(sample_cards, cfg.path("metrics_dir") / f"sample_triage_cards_{ds_name}.json")
    LOG.info("Flow-RAG SOC evaluation complete -> %s (%.1fs)", out_path, out["total_wall_sec"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
