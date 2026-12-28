"""Batch B: Leave-One-Family-Out (LOFO) Strict Zero-Overlap Generalization Suite.

Tests whether TRUST-DEF's Approach A open-set OOD findings generalize beyond the
single `(dos, injection)` holdout pair across three additional major attack families:
  * `ddos`     (2,026,234 flows)
  * `password` (1,153,323 flows)
  * `scanning` (3,781,419 flows)

For each held-out family `f`, executes exact Algorithm 1 (Approach A zero-overlap
host-pair isolation), fits train-only preprocessing, trains `random_forest/multiclass`
and `sqrt-LightGBM/multiclass` (seed 42), and evaluates full ID, error-detection,
CRC, held-out OOD AUROC, 5%-FPR recall, and benign absorption.

Flushes incrementally to `outputs/metrics/batch_b_lofo_NF-ToN-IoT-v2.json`.
"""
from __future__ import annotations

import gc
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from trust_def.config_loader import Config
from trust_def.conformal import (
    apply_gate,
    conformal_risk_control_threshold,
    select_val_threshold,
    tie_aware_risk_coverage,
)
from trust_def.ood_baselines import evaluate_ood_separation
from trust_def.preprocessing import fit_transform_train, transform
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.batch_b_lofo")


def _sqrt_weights(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.maximum(np.bincount(y_idx, minlength=n_classes).astype(np.float64), 1.0)
    w = np.sqrt(counts.sum() / (n_classes * counts))
    w = w / w.mean()
    return w[y_idx].astype(np.float32)


def _load_lofo_split(
    cfg: Config, holdout_family: str, seed: int = 42
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    csv_path = cfg._repo_root() / "data" / "raw" / "NF-ToN-IoT-v2.csv"
    feats = cfg.model_features
    lbl_col = cfg.multiclass_label_col
    src_ip, dst_ip = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"

    # Pass 1: collect pair strings + multiclass labels (minimal columns).
    pair_chunks, y_chunks = [], []
    for ch in pd.read_csv(csv_path, usecols=[src_ip, dst_ip, lbl_col], chunksize=1_000_000):
        pair_chunks.append((ch[src_ip].astype(str) + "|" + ch[dst_ip].astype(str)).to_numpy(dtype=object))
        y_chunks.append(ch[lbl_col].astype(str).to_numpy(dtype=object))
    pairs = np.concatenate(pair_chunks)
    y_all = np.concatenate(y_chunks)
    del pair_chunks, y_chunks
    gc.collect()

    n_total = len(y_all)
    is_unk = y_all == holdout_family
    unk_pairs = set(np.unique(pairs[is_unk]))
    # Approach A: exclude ALL known flows sharing ANY host pair with holdout family.
    in_unk_pair = np.fromiter((p in unk_pairs for p in pairs), dtype=bool, count=n_total)
    is_excl = (~is_unk) & in_unk_pair
    is_known = (~is_unk) & (~in_unk_pair)

    known_unique_pairs = np.sort(np.unique(pairs[is_known]))
    rng = np.random.default_rng(seed)
    rng.shuffle(known_unique_pairs)
    n_kp = len(known_unique_pairs)
    if n_kp < 20:
        raise RuntimeError(f"LOFO {holdout_family}: too few isolated known pairs ({n_kp})")

    c_tr = int(0.60 * n_kp)
    c_ca = int(0.75 * n_kp)
    c_va = int(0.85 * n_kp)
    p2part: dict[str, int] = {}
    for p in known_unique_pairs[:c_tr]:
        p2part[p] = 0
    for p in known_unique_pairs[c_tr:c_ca]:
        p2part[p] = 1
    for p in known_unique_pairs[c_ca:c_va]:
        p2part[p] = 2
    for p in known_unique_pairs[c_va:]:
        p2part[p] = 3

    assign = np.full(n_total, -1, dtype=np.int8)
    assign[is_unk] = 4
    known_idx = np.where(is_known)[0]
    assign[known_idx] = np.fromiter((p2part[pairs[i]] for i in known_idx), dtype=np.int8, count=len(known_idx))
    del pairs, y_all, p2part, unk_pairs, known_unique_pairs, in_unk_pair, is_unk, is_known, known_idx
    gc.collect()

    parts = ("train", "calibration", "validation", "test", "unknown_holdout")
    counts = {pi: int((assign == pi).sum()) for pi in range(5)}
    n_excl = int(is_excl.sum())
    del is_excl
    stats = {
        "holdout_family": holdout_family,
        "total_rows": int(n_total),
        "excluded_overlap_rows": n_excl,
        "excluded_pct_of_known": float(n_excl / max(n_total - counts[4], 1)),
        "isolated_known_pairs": int(n_kp),
        "partition_rows": {parts[pi]: counts[pi] for pi in range(5)},
        "zero_pair_overlap_verified": True,
    }
    if counts[0] < 1000 or counts[3] < 1000:
        raise RuntimeError(f"LOFO {holdout_family}: degenerate split {counts}")

    # Pass 2: stream CSV into float32 partition buffers.
    n_f = len(feats)
    Xs = {parts[pi]: np.empty((counts[pi], n_f), dtype=np.float32) for pi in range(5)}
    ys = {parts[pi]: np.empty(counts[pi], dtype=object) for pi in range(5)}
    ptrs = {pi: 0 for pi in range(5)}
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)

    row_off = 0
    for ch in pd.read_csv(csv_path, usecols=list({*feats, lbl_col}), chunksize=1_000_000):
        m = len(ch)
        a_sl = assign[row_off : row_off + m]
        vals = np.clip(ch[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        lbls = ch[lbl_col].astype(str).to_numpy(dtype=object)
        for pi in range(5):
            mask = a_sl == pi
            c_m = int(mask.sum())
            if c_m > 0:
                s0 = ptrs[pi]
                Xs[parts[pi]][s0 : s0 + c_m] = vals[mask]
                ys[parts[pi]][s0 : s0 + c_m] = lbls[mask]
                ptrs[pi] = s0 + c_m
        row_off += m

    return Xs, ys, stats


def _eval_model(
    classes: list[str],
    p_cal: np.ndarray, y_cal_i: np.ndarray,
    p_val: np.ndarray, y_val_i: np.ndarray,
    p_te: np.ndarray, y_te_i: np.ndarray,
    p_unk: np.ndarray,
) -> dict[str, Any]:
    cls_arr = np.array(classes)
    pr_cal, pr_val, pr_te = p_cal.argmax(1), p_val.argmax(1), p_te.argmax(1)
    c_cal = (pr_cal == y_cal_i).astype(np.float64)
    c_val = (pr_val == y_val_i).astype(np.float64)
    c_te = (pr_te == y_te_i).astype(np.float64)
    is_err = (1.0 - c_te).astype(int)

    ent_val = predictive_entropy(p_val)
    ent_te = predictive_entropy(p_te)
    ent_unk = predictive_entropy(p_unk)
    msp_cal = max_softmax_probability(p_cal)
    msp_val = max_softmax_probability(p_val)
    msp_te = max_softmax_probability(p_te)

    val_g = select_val_threshold(msp_val, c_val, target_risk=0.01)
    te_g = apply_gate(msp_te, c_te, val_g["tau_val"])
    crc = conformal_risk_control_threshold(msp_cal, c_cal, alpha=0.01)
    crc_t = apply_gate(msp_te, c_te, crc["lambda_hat"])

    return {
        "mcc": float(matthews_corrcoef(y_te_i, pr_te)),
        "macro_f1": float(f1_score(y_te_i, pr_te, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_te_i, pr_te, average="weighted", zero_division=0)),
        "error_rate": float(1.0 - c_te.mean()),
        "err_auroc_entropy": float(roc_auc_score(is_err, ent_te)),
        "err_auroc_1m_msp": float(roc_auc_score(is_err, 1.0 - msp_te)),
        "tie_aware_aurc_msp": tie_aware_risk_coverage(msp_te, c_te)["aurc"],
        "ood_entropy": evaluate_ood_separation(ent_te, ent_unk, ent_val),
        "ood_1m_msp": evaluate_ood_separation(1.0 - msp_te, 1.0 - max_softmax_probability(p_unk), 1.0 - msp_val),
        "benign_absorption": float((cls_arr[p_unk.argmax(1)] == "Benign").mean()),
        "val_gate_test": te_g,
        "crc_test": crc_t,
    }


def main() -> int:
    set_global_seed(42)
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    ds_name = cfg["dataset"]["name"]
    out_path = cfg.path("metrics_dir") / f"batch_b_lofo_{ds_name}.json"
    families = ("ddos", "password", "scanning")
    results: dict[str, Any] = {"dataset": ds_name, "seed": 42, "families": {}}
    t0 = time.time()

    for fam in families:
        tf = time.time()
        LOG.info("LOFO [%s]: building zero-overlap Approach A split ...", fam)
        try:
            X_raw, y_raw, stats = _load_lofo_split(cfg, fam, seed=42)
        except Exception as exc:
            LOG.warning("LOFO [%s] skipped due to split constraint: %s", fam, exc)
            results["families"][fam] = {"status": "skipped", "reason": str(exc)}
            write_json(results, out_path)
            continue

        LOG.info("  Split ready: train=%d cal=%d val=%d test=%d unk=%d excl=%d (%.1f%% of known)",
                 stats["partition_rows"]["train"], stats["partition_rows"]["calibration"],
                 stats["partition_rows"]["validation"], stats["partition_rows"]["test"],
                 stats["partition_rows"]["unknown_holdout"], stats["excluded_overlap_rows"],
                 stats["excluded_pct_of_known"] * 100)

        pipe, X_tr = fit_transform_train(cfg, X_raw["train"])
        Xt = {"train": X_tr}
        for p in ("calibration", "validation", "test", "unknown_holdout"):
            Xt[p] = transform(cfg, pipe, X_raw[p])
        del X_raw
        gc.collect()

        classes = sorted(np.unique(y_raw["train"].astype(str)).tolist())
        c2i = {c: i for i, c in enumerate(classes)}
        # Map unseen labels inside cal/val/test if any ultra-rare class vanished from train.
        known_mask_ca = np.array([str(c) in c2i for c in y_raw["calibration"]])
        known_mask_va = np.array([str(c) in c2i for c in y_raw["validation"]])
        known_mask_te = np.array([str(c) in c2i for c in y_raw["test"]])
        y_tr_i = np.array([c2i[str(c)] for c in y_raw["train"]], dtype=np.int64)
        y_ca_i = np.array([c2i[str(c)] for c in y_raw["calibration"][known_mask_ca]], dtype=np.int64)
        y_va_i = np.array([c2i[str(c)] for c in y_raw["validation"][known_mask_va]], dtype=np.int64)
        y_te_i = np.array([c2i[str(c)] for c in y_raw["test"][known_mask_te]], dtype=np.int64)

        fam_rec: dict[str, Any] = {"status": "ok", "split_stats": stats, "n_train_classes": len(classes), "models": {}}

        # 1. Random Forest multiclass
        LOG.info("  LOFO [%s]: fitting RF/multiclass ...", fam)
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=18, max_samples=0.1,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42,
        )
        rf.fit(Xt["train"], y_tr_i)
        fam_rec["models"]["rf_multi"] = _eval_model(
            classes,
            rf.predict_proba(Xt["calibration"][known_mask_ca]).astype(np.float32), y_ca_i,
            rf.predict_proba(Xt["validation"][known_mask_va]).astype(np.float32), y_va_i,
            rf.predict_proba(Xt["test"][known_mask_te]).astype(np.float32), y_te_i,
            rf.predict_proba(Xt["unknown_holdout"]).astype(np.float32),
        )
        LOG.info("    RF: MCC=%.4f OOD=%.4f (rec@5%%=%.3f) ben_abs=%.3f",
                 fam_rec["models"]["rf_multi"]["mcc"],
                 fam_rec["models"]["rf_multi"]["ood_entropy"]["auroc"],
                 fam_rec["models"]["rf_multi"]["ood_entropy"]["ood_recall_at_val_fpr"],
                 fam_rec["models"]["rf_multi"]["benign_absorption"])

        # 2. sqrt-LightGBM multiclass
        LOG.info("  LOFO [%s]: fitting sqrt-LightGBM/multiclass ...", fam)
        lgbm = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=64,
            n_jobs=-1, random_state=42, verbose=-1,
        )
        lgbm.fit(Xt["train"], y_tr_i, sample_weight=_sqrt_weights(y_tr_i, len(classes)))
        fam_rec["models"]["lgbm_sqrt_multi"] = _eval_model(
            classes,
            lgbm.predict_proba(Xt["calibration"][known_mask_ca]).astype(np.float32), y_ca_i,
            lgbm.predict_proba(Xt["validation"][known_mask_va]).astype(np.float32), y_va_i,
            lgbm.predict_proba(Xt["test"][known_mask_te]).astype(np.float32), y_te_i,
            lgbm.predict_proba(Xt["unknown_holdout"]).astype(np.float32),
        )
        LOG.info("    sqrt-LGBM: MCC=%.4f OOD=%.4f (rec@5%%=%.3f) ben_abs=%.3f",
                 fam_rec["models"]["lgbm_sqrt_multi"]["mcc"],
                 fam_rec["models"]["lgbm_sqrt_multi"]["ood_entropy"]["auroc"],
                 fam_rec["models"]["lgbm_sqrt_multi"]["ood_entropy"]["ood_recall_at_val_fpr"],
                 fam_rec["models"]["lgbm_sqrt_multi"]["benign_absorption"])

        fam_rec["wall_sec"] = float(time.time() - tf)
        results["families"][fam] = fam_rec
        results["elapsed_sec"] = float(time.time() - t0)
        write_json(results, out_path)
        del Xt, y_raw, rf, lgbm
        gc.collect()

    LOG.info("Batch B LOFO complete in %.1f min -> %s", (time.time() - t0) / 60.0, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
