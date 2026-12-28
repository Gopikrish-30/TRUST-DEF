"""Batch A Reviewer-Defense Fixes for TRUST-DEF (Neurocomputing Q1 upgrade).

Runs ALL Batch A experiments on Apple M4 (MPS + CPU) and flushes incrementally to
`outputs/metrics/batch_a_fixes_NF-ToN-IoT-v2.json` after each sub-experiment:

  1. Fix #7a: Buffered `EvidenceLog.append_batch()` benchmark (1,000 records).
  2. Fix #7b: `LogReg` (binary & multiclass) on exact Stage 3 split with `calext`
              (Temp vs Isotonic vs Beta/Dirichlet + AECE).
  3. Fix #7c: Randomized APS (`randomized_aps_qhat/sets`) on binary RF, LGBM, and
              FT-Transformer (resolving deterministic binary APS `avg_set_size=2.0`).
  4. Fix #1 : Matched-size, matched-class-ratio control split WITH host-pair overlap
              vs. official Stage 3 Approach A (ZERO overlap), isolating the pure
              overlap effect on RF (bin/multi) and sqrt-LightGBM (multi).
  5. Fix #3 : Tier-3 `Flow-RAG` on top of BEST Tier-1 models (`RF/multi` and
              `sqrt-LightGBM/multi`) using a 200k rare-preserving train bank &
              100k query evaluation via exact chunked MPS L2 k-NN.
  6. Fix #5 : Reverse cross-dataset transfer (`NF-UNSW-NB15-v2 -> NF-ToN-IoT-v2`)
              + Saerens et al. (2002) EM label-prior-shift correction (`ToN -> UNSW`).
  7. Fix #6 : Constrained feature-space FGSM / PGD adversarial evasion on
              `ft_transformer/binary` + 4-mode telemetry corruption across
              `RF/binary`, `LightGBM/binary`, and `ft_transformer/binary`.
"""
from __future__ import annotations

import gc
import tempfile
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

from trust_def.calibration_ext import compute_calibration_metrics, evaluate_all_calibrators
from trust_def.config_loader import Config
from trust_def.conformal import (
    conformal_aps_qhat,
    conformal_aps_sets,
    randomized_aps_qhat,
    randomized_aps_sets,
    summarize_conformal_sets,
)
from trust_def.datasets import load_bundle_arrays
from trust_def.evidence_log import EventRecord, EvidenceLog
from trust_def.flow_rag import evaluate_rag_ood
from trust_def.ood_baselines import DriftAwareGate, MahalanobisOOD, evaluate_ood_separation
from trust_def.preprocessing import fit_transform_train, load_pipeline, transform
from trust_def.train_neural import FTTransformerClassifier, select_device
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.batch_a")


def _sample_idx(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False).astype(np.int64))


def _sqrt_weights(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.maximum(np.bincount(y_idx, minlength=n_classes).astype(np.float64), 1.0)
    w = np.sqrt(counts.sum() / (n_classes * counts))
    w = w / w.mean()
    return w[y_idx].astype(np.float32)


def _load_unsw_raw(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load raw float32 features, binary labels, and host-pair keys for NF-UNSW-NB15-v2."""
    csv_path = cfg._repo_root() / "data" / "raw" / "NF-UNSW-NB15-v2.csv"
    feats = cfg.model_features
    src_ip, dst_ip = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
    usecols = list({*feats, cfg.binary_label_col, src_ip, dst_ip})
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)
    xs, ys, pairs = [], [], []
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=1_000_000):
        vals = np.clip(chunk[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        xs.append(vals)
        ys.append(chunk[cfg.binary_label_col].to_numpy(dtype=np.int8))
        p = (chunk[src_ip].astype(str) + "|" + chunk[dst_ip].astype(str)).to_numpy(dtype=object)
        pairs.append(p)
    return np.vstack(xs), np.concatenate(ys), np.concatenate(pairs)


def _exact_knn_mps(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_query: np.ndarray,
    k: int = 15,
    device: torch.device | None = None,
    q_batch: int = 2048,
) -> dict[str, np.ndarray]:
    """Exact L2 k-NN using GPU/MPS matrix ops (identical distances to sklearn brute)."""
    if device is None:
        device = select_device("auto")
    classes = np.unique(y_ref)
    c2i = {c: i for i, c in enumerate(classes)}
    y_ref_i = np.array([c2i[c] for c in y_ref], dtype=np.int64)

    ref_t = torch.from_numpy(np.asarray(X_ref, dtype=np.float32)).to(device)
    ref_norm2 = (ref_t * ref_t).sum(dim=1, keepdim=True).T  # [1, N_ref]
    n_q = len(X_query)
    dists_all = np.empty((n_q, k), dtype=np.float32)
    idxs_all = np.empty((n_q, k), dtype=np.int32)

    with torch.no_grad():
        for start in range(0, n_q, q_batch):
            end = min(start + q_batch, n_q)
            qt = torch.from_numpy(np.asarray(X_query[start:end], dtype=np.float32)).to(device)
            q_norm2 = (qt * qt).sum(dim=1, keepdim=True)  # [B, 1]
            d2 = (q_norm2 + ref_norm2 - 2.0 * (qt @ ref_t.T)).clamp_min_(0.0)
            top_d2, top_idx = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
            dists_all[start:end] = torch.sqrt(top_d2).cpu().numpy()
            idxs_all[start:end] = top_idx.cpu().numpy().astype(np.int32)

    nbr_y = y_ref_i[idxs_all]
    w = 1.0 / np.maximum(dists_all, 1e-6)
    w_sum = np.maximum(w.sum(axis=1), 1e-9)
    vote_probs = np.zeros((n_q, len(classes)), dtype=np.float32)
    for ci in range(len(classes)):
        vote_probs[:, ci] = (w * (nbr_y == ci)).sum(axis=1) / w_sum
    top_c = vote_probs.argmax(axis=1)
    return {
        "mean_distance": dists_all.mean(axis=1),
        "min_distance": dists_all[:, 0],
        "vote_pred": classes[top_c],
        "vote_conf": vote_probs[np.arange(n_q), top_c],
    }


def _rare_preserving_idx(y: np.ndarray, max_rows: int = 200_000, seed: int = 42) -> np.ndarray:
    y_s = np.asarray(y).astype(str)
    if len(y_s) <= max_rows:
        return np.arange(len(y_s), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_s, return_counts=True)
    keep, large, used = [], [], 0
    for c, cnt in zip(classes, counts):
        idx = np.where(y_s == c)[0]
        if cnt <= 10_000:
            keep.append(idx)
            used += len(idx)
        else:
            large.append(idx)
    rem = max(max_rows - used, 0)
    tot = sum(len(a) for a in large)
    for idx in large:
        take = max(1, min(len(idx), int(round(rem * len(idx) / tot))))
        keep.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(keep))


def _saerens_em_prior_shift(
    proba_target: np.ndarray, p_train: np.ndarray, max_iter: int = 200, tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Saerens et al. (2002) EM algorithm for unsupervised label-prior-shift adaptation."""
    p_src = np.clip(np.asarray(p_train, dtype=np.float64), 1e-9, 1.0)
    p_src /= p_src.sum()
    p_est = p_src.copy()
    post = np.clip(np.asarray(proba_target, dtype=np.float64), 1e-12, 1.0)
    for _ in range(max_iter):
        ratio = np.clip(p_est / p_src, 1e-12, 1e12)
        adj = post * ratio[None, :]
        adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1e-12)
        p_new = adj.mean(axis=0)
        if np.max(np.abs(p_new - p_est)) < tol:
            p_est = p_new
            break
        p_est = p_new
    ratio = np.clip(p_est / p_src, 1e-12, 1e12)
    adj = post * ratio[None, :]
    adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1e-12)
    return adj.astype(np.float32), p_est


def _load_ft_binary(cfg: Config, n_features: int, device: torch.device) -> FTTransformerClassifier:
    ckpt = cfg._repo_root() / "data" / "processed" / "models" / "NF-ToN-IoT-v2_ft_transformer_binary_seed42.pt"
    model = FTTransformerClassifier(
        n_features=n_features, n_classes=2, d_token=64, n_heads=4, n_layers=2, dropout=0.1, evidential=False
    ).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def _predict_ft(model: FTTransformerClassifier, X: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    probs = np.empty((len(X), 2), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            xb = torch.from_numpy(np.asarray(X[start:end], dtype=np.float32)).to(device)
            logits = model(xb)
            probs[start:end] = F.softmax(logits, dim=-1).cpu().numpy()
    return probs


def _build_matched_control_split(
    cfg: Config,
    ym_ref: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Load full 15.54M known pool (WITH 94 shared pairs!) & sample exact Approach A sizes & class counts."""
    csv_path = cfg._repo_root() / "data" / "raw" / "NF-ToN-IoT-v2.csv"
    feats = cfg.model_features
    lbl_col = cfg.multiclass_label_col
    holdout = set(cfg["unknown_attack"]["held_out_classes"])

    # Exact target counts per (partition, class) from official Approach A.
    targets: dict[str, dict[str, int]] = {}
    for part in ("train", "calibration", "validation", "test"):
        cs, cnts = np.unique(ym_ref[part].astype(str), return_counts=True)
        targets[part] = {str(c): int(n) for c, n in zip(cs, cnts)}
    need_total: dict[str, int] = {}
    for part in targets:
        for c, n in targets[part].items():
            need_total[c] = need_total.get(c, 0) + n

    # Pass 1: collect labels & count known rows per class (fast, single column).
    y_all_list = []
    for ch in pd.read_csv(csv_path, usecols=[lbl_col], chunksize=1_000_000):
        y_all_list.append(ch[lbl_col].astype(str).to_numpy())
    y_all = np.concatenate(y_all_list)

    rng = np.random.default_rng(seed)
    assign = np.full(len(y_all), -1, dtype=np.int8)  # 0=tr,1=cal,2=val,3=te,4=unk
    parts = ("train", "calibration", "validation", "test")
    unk_mask = np.isin(y_all, list(holdout))
    assign[unk_mask] = 4

    for cls_name, tot_need in need_total.items():
        pool_idx = np.where((y_all == cls_name) & (~unk_mask))[0]
        if len(pool_idx) < tot_need:
            raise RuntimeError(f"Class {cls_name}: pool {len(pool_idx)} < target {tot_need}")
        chosen = rng.choice(pool_idx, size=tot_need, replace=False)
        cursor = 0
        for pi, part in enumerate(parts):
            cnt = targets[part].get(cls_name, 0)
            if cnt > 0:
                assign[chosen[cursor : cursor + cnt]] = pi
                cursor += cnt

    # Pass 2: stream CSV into compact preallocated float32 arrays.
    counts = {pi: int((assign == pi).sum()) for pi in range(5)}
    n_f = len(feats)
    Xs = {p: np.empty((counts[pi], n_f), dtype=np.float32) for pi, p in enumerate((*parts, "unknown_holdout"))}
    ys = {p: np.empty(counts[pi], dtype=object) for pi, p in enumerate((*parts, "unknown_holdout"))}
    ptrs = {pi: 0 for pi in range(5)}
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)

    row_off = 0
    for ch in pd.read_csv(csv_path, usecols=list({*feats, lbl_col}), chunksize=1_000_000):
        m = len(ch)
        a_sl = assign[row_off : row_off + m]
        vals = np.clip(ch[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        lbls = ch[lbl_col].astype(str).to_numpy(dtype=object)
        for pi, p in enumerate((*parts, "unknown_holdout")):
            mask = a_sl == pi
            c_m = int(mask.sum())
            if c_m > 0:
                s0 = ptrs[pi]
                Xs[p][s0 : s0 + c_m] = vals[mask]
                ys[p][s0 : s0 + c_m] = lbls[mask]
                ptrs[pi] = s0 + c_m
        row_off += m

    return Xs, ys


def main() -> int:
    set_global_seed(42)
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    ds_name = cfg["dataset"]["name"]
    feats = cfg.model_features
    device = select_device("auto")
    LOG.info("Batch A starting | device=%s", device)

    out_path = cfg.path("metrics_dir") / f"batch_a_fixes_{ds_name}.json"
    results: dict[str, Any] = {"dataset": ds_name, "device": str(device)}
    t_all = time.time()

    def _flush() -> None:
        results["elapsed_sec"] = float(time.time() - t_all)
        write_json(results, out_path)

    # ------------------------------------------------------------------
    # 1. Fix #7a: Buffered EvidenceLog.append_batch() benchmark
    # ------------------------------------------------------------------
    LOG.info("[1/7] Benchmarking buffered EvidenceLog.append_batch() (1,000 records) ...")
    dummy_records = [
        EventRecord(
            event_id=f"batch-bench-{i}", timestamp=time.time(), dataset=ds_name, split="test",
            model="rf", model_version="v2", task="multiclass", predicted_class="Benign",
            probability_vector=[0.95, 0.05], uncertainty=0.05, drift_score=1.2, ood_score=0.4,
            trust_score=0.95, policy_action="DEFER", feature_schema_version="nfv2-37",
        )
        for i in range(1000)
    ]
    with tempfile.TemporaryDirectory() as td:
        ev = EvidenceLog(Path(td) / "batched.jsonl", hash_chain=True)
        tb = time.time()
        ev.append_batch(dummy_records)
        dt_batch = time.time() - tb
        tv = time.time()
        ver = ev.verify()
        dt_ver = time.time() - tv
    results["evidence_log_batched_benchmark"] = {
        "n_records": 1000,
        "append_batch_total_sec": float(dt_batch),
        "append_batch_us_per_record": float(dt_batch * 1e3),
        "verify_sec": float(dt_ver),
        "chain_ok": bool(ver["ok"]),
        "speedup_vs_unbatched_2260us": float(2260.090583 / max(dt_batch * 1e3, 1e-6)),
    }
    _flush()
    LOG.info("  EvidenceLog batched: %.1f us/record (%.1fx speedup), chain_ok=%s",
             results["evidence_log_batched_benchmark"]["append_batch_us_per_record"],
             results["evidence_log_batched_benchmark"]["speedup_vs_unbatched_2260us"],
             ver["ok"])

    # Load official Stage 3 Approach A arrays once.
    X_raw, yb, ym, _ = load_bundle_arrays(cfg)
    pipe = load_pipeline(cfg)
    Xt = {p: transform(cfg, pipe, X_raw[p]) for p in X_raw}
    # Save raw train min/max bounds for constrained PGD later, then free X_raw.
    train_raw_ref = X_raw["train"][:200_000]
    std_min = Xt["train"].min(axis=0).astype(np.float32)
    std_max = Xt["train"].max(axis=0).astype(np.float32)
    del X_raw, train_raw_ref
    gc.collect()

    mc_classes = sorted(np.unique(ym["train"]).astype(str).tolist())
    mc_idx = {c: i for i, c in enumerate(mc_classes)}
    ym_tr = np.array([mc_idx[str(c)] for c in ym["train"]], dtype=np.int64)
    ym_ca = np.array([mc_idx[str(c)] for c in ym["calibration"]], dtype=np.int64)
    ym_va = np.array([mc_idx[str(c)] for c in ym["validation"]], dtype=np.int64)
    ym_te = np.array([mc_idx[str(c)] for c in ym["test"]], dtype=np.int64)
    yb_tr = yb["train"].astype(np.int64)
    yb_ca = yb["calibration"].astype(np.int64)
    yb_va = yb["validation"].astype(np.int64)
    yb_te = yb["test"].astype(np.int64)

    # ------------------------------------------------------------------
    # 2. Fix #7b: LogReg extended calibration (Temp/Iso/Beta/Dirichlet)
    # ------------------------------------------------------------------
    LOG.info("[2/7] Running LogReg (bin & multi) extended calibration ...")
    logreg_calext: dict[str, Any] = {}
    for task in ("binary", "multiclass"):
        t0 = time.time()
        if task == "binary":
            classes, yt_tr, yt_ca, yt_te = ["0", "1"], yb_tr, yb_ca, yb_te
        else:
            classes, yt_tr, yt_ca, yt_te = mc_classes, ym_tr, ym_ca, ym_te
        clf_lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)
        clf_lr.fit(Xt["train"], yt_tr)
        p_cal = clf_lr.predict_proba(Xt["calibration"]).astype(np.float32)
        p_te = clf_lr.predict_proba(Xt["test"]).astype(np.float32)
        cls_arr = np.array(classes)
        ce = evaluate_all_calibrators(
            classes, p_cal, cls_arr[yt_ca], p_te, cls_arr[yt_te],
            n_bins=15, max_fit_rows=480_567, seed=42,
        )
        logreg_calext[task] = {
            "wall_sec": float(time.time() - t0),
            "mcc": float(matthews_corrcoef(yt_te, p_te.argmax(1))),
            "macro_f1": float(f1_score(yt_te, p_te.argmax(1), average="macro", zero_division=0)),
            "calibration_ext": ce,
        }
        LOG.info("  LogReg/%s: best_ece=%s (%.4f) best_nll=%s (%.4f)",
                 task, ce["best_by_ece"], ce["methods"][ce["best_by_ece"]]["ece"],
                 ce["best_by_nll"], ce["methods"][ce["best_by_nll"]]["nll"])
    results["logreg_calext"] = logreg_calext
    _flush()

    # ------------------------------------------------------------------
    # 3. Fix #7c + #3 + #5b + #6: Train RF/bin, LGBM/bin, RF/multi, sqrt-LGBM/multi
    # ------------------------------------------------------------------
    LOG.info("[3/7] Fitting best Tier-1 models on Approach A + loading UNSW ...")
    X_unsw_raw, yb_unsw, pairs_unsw = _load_unsw_raw(cfg)
    X_unsw = transform(cfg, pipe, X_unsw_raw)
    del X_unsw_raw, pairs_unsw
    gc.collect()

    maha = MahalanobisOOD.fit(Xt["train"], ym["train"], max_fit_rows=200_000, seed=42)
    maha_val = maha.score(Xt["validation"])
    maha_te = maha.score(Xt["test"])
    maha_unk = maha.score(Xt["unknown_holdout"])
    maha_unsw = maha.score(X_unsw)

    # Load FT-Transformer binary (saved checkpoint) for randomized APS + PGD + corruption!
    ft_bin = _load_ft_binary(cfg, Xt["train"].shape[1], device)
    p_ft_cal = _predict_ft(ft_bin, Xt["calibration"], device)
    p_ft_te = _predict_ft(ft_bin, Xt["test"], device)

    # Fit RF/bin, LGBM/bin on Approach A.
    rf_bin = RandomForestClassifier(
        n_estimators=100, max_depth=18, max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )
    rf_bin.fit(Xt["train"], yb_tr)
    p_rfb_cal = rf_bin.predict_proba(Xt["calibration"]).astype(np.float32)
    p_rfb_val = rf_bin.predict_proba(Xt["validation"]).astype(np.float32)
    p_rfb_te = rf_bin.predict_proba(Xt["test"]).astype(np.float32)
    p_rfb_unsw = rf_bin.predict_proba(X_unsw).astype(np.float32)

    lgb_bin = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=64,
        class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1,
    )
    lgb_bin.fit(Xt["train"], yb_tr)
    p_lgb_cal = lgb_bin.predict_proba(Xt["calibration"]).astype(np.float32)
    p_lgb_val = lgb_bin.predict_proba(Xt["validation"]).astype(np.float32)
    p_lgb_te = lgb_bin.predict_proba(Xt["test"]).astype(np.float32)
    p_lgb_unsw = lgb_bin.predict_proba(X_unsw).astype(np.float32)

    # Randomized APS vs Deterministic APS on binary!
    raps_out: dict[str, Any] = {}
    for name, pc, pt in [
        ("random_forest_bin", p_rfb_cal, p_rfb_te),
        ("lightgbm_bin", p_lgb_cal, p_lgb_te),
        ("ft_transformer_bin", p_ft_cal, p_ft_te),
    ]:
        qd = conformal_aps_qhat(pc, yb_ca, alpha=0.05)
        det_s = summarize_conformal_sets(conformal_aps_sets(pt, qd), yb_te)
        qr = randomized_aps_qhat(pc, yb_ca, alpha=0.05, seed=42)
        rnd_s = summarize_conformal_sets(randomized_aps_sets(pt, qr, seed=123), yb_te)
        raps_out[name] = {
            "deterministic_aps": {"qhat": qd, **det_s},
            "randomized_aps": {"qhat": qr, **rnd_s},
        }
        LOG.info("  APS/%s: det size=%.3f sing=%.3f | rand size=%.3f sing=%.3f cov=%.4f",
                 name, det_s["avg_set_size"], det_s["singleton_rate"],
                 rnd_s["avg_set_size"], rnd_s["singleton_rate"], rnd_s["empirical_coverage"])
    results["binary_randomized_aps"] = raps_out
    _flush()

    # ------------------------------------------------------------------
    # 4. Fix #5b: Saerens (2002) EM prior-shift correction on ToN -> UNSW
    # ------------------------------------------------------------------
    LOG.info("[4/7] Running Saerens EM prior-shift correction (ToN -> UNSW) ...")
    p_src_bin = np.bincount(yb_tr, minlength=2).astype(np.float64) / len(yb_tr)
    true_unsw_atk = float(yb_unsw.mean())
    prior_shift: dict[str, Any] = {
        "source_train_attack_prior": float(p_src_bin[1]),
        "true_unsw_attack_prior": true_unsw_atk,
        "models": {},
    }
    for name, pu, p_val_m in [
        ("random_forest_bin", p_rfb_unsw, p_rfb_val),
        ("lightgbm_bin", p_lgb_unsw, p_lgb_val),
    ]:
        p_adj, p_est = _saerens_em_prior_shift(pu, p_src_bin)
        raw_metrics = compute_calibration_metrics(pu, yb_unsw)
        adj_metrics = compute_calibration_metrics(p_adj, yb_unsw)
        ent_thr = float(np.quantile(predictive_entropy(p_val_m), 0.95))
        prior_shift["models"][name] = {
            "estimated_unsw_attack_prior": float(p_est[1]),
            "before": {
                "mcc": float(matthews_corrcoef(yb_unsw, pu.argmax(1))),
                "macro_f1": float(f1_score(yb_unsw, pu.argmax(1), average="macro", zero_division=0)),
                "auroc": float(roc_auc_score(yb_unsw, pu[:, 1])),
                "ent_defer_val5pct": float((predictive_entropy(pu) > ent_thr).mean()),
                **raw_metrics,
            },
            "after_saerens_em": {
                "mcc": float(matthews_corrcoef(yb_unsw, p_adj.argmax(1))),
                "macro_f1": float(f1_score(yb_unsw, p_adj.argmax(1), average="macro", zero_division=0)),
                "auroc": float(roc_auc_score(yb_unsw, p_adj[:, 1])),
                "ent_defer_val5pct": float((predictive_entropy(p_adj) > ent_thr).mean()),
                **adj_metrics,
            },
        }
        LOG.info("  PriorShift/%s: est_atk=%.4f (true=%.4f) | MCC %.4f->%.4f | ECE %.4f->%.4f",
                 name, p_est[1], true_unsw_atk,
                 prior_shift["models"][name]["before"]["mcc"],
                 prior_shift["models"][name]["after_saerens_em"]["mcc"],
                 raw_metrics["ece"], adj_metrics["ece"])
    results["saerens_prior_shift_ton_to_unsw"] = prior_shift
    _flush()

    # ------------------------------------------------------------------
    # 5. Fix #6: Constrained PGD/FGSM + 3-model Telemetry Corruption
    # ------------------------------------------------------------------
    LOG.info("[5/7] Running constrained FGSM/PGD + 3-model telemetry corruption ...")
    vol_cols = [
        i for i, f in enumerate(feats)
        if any(tok in f for tok in ("BYTES", "PKTS", "DURATION", "LONGEST", "SHORTEST", "FLOW_DURATION"))
    ]
    sub_idx = _sample_idx(len(Xt["test"]), 25_000, 42)
    X_sub = Xt["test"][sub_idx]
    y_sub = yb_te[sub_idx]
    m_sub = maha_te[sub_idx]
    m_thr = float(np.quantile(maha_val, 0.95))

    # Constrained FGSM & 5-step PGD on attack flows (standardized, clipped to train min/max).
    atk_idx = np.where(y_sub == 1)[0][:5000]
    X_atk = X_sub[atk_idx].copy()
    y_atk = np.ones(len(X_atk), dtype=np.int64)
    lo_t = torch.from_numpy(std_min).to(device)
    hi_t = torch.from_numpy(std_max).to(device)
    adv_results: dict[str, Any] = {"n_attack_flows": int(len(X_atk)), "fgsm": {}, "pgd5": {}}

    base_p_atk = _predict_ft(ft_bin, X_atk, device)
    base_maha_atk = maha.score(X_atk)
    adv_results["clean"] = {
        "attack_recall": float((base_p_atk.argmax(1) == 1).mean()),
        "mean_entropy": float(predictive_entropy(base_p_atk).mean()),
        "maha_flag_rate": float((base_maha_atk > m_thr).mean()),
    }
    x0_t = torch.from_numpy(X_atk).to(device)
    yt_t = torch.from_numpy(y_atk).to(device)

    for eps in (0.05, 0.1, 0.2, 0.5):
        # FGSM
        x_adv = x0_t.clone().detach().requires_grad_(True)
        loss = F.cross_entropy(ft_bin(x_adv), yt_t)
        loss.backward()
        with torch.no_grad():
            x_fgsm = torch.clamp(x0_t + eps * x_adv.grad.sign(), lo_t, hi_t)
        xf_np = x_fgsm.cpu().numpy()
        pf = _predict_ft(ft_bin, xf_np, device)
        mf = maha.score(xf_np)
        adv_results["fgsm"][str(eps)] = {
            "attack_recall": float((pf.argmax(1) == 1).mean()),
            "mean_entropy": float(predictive_entropy(pf).mean()),
            "maha_flag_rate": float((mf > m_thr).mean()),
        }
        # 5-step PGD
        step = eps / 2.5
        xp = x0_t.clone().detach()
        for _ in range(5):
            xp.requires_grad_(True)
            loss_p = F.cross_entropy(ft_bin(xp), yt_t)
            loss_p.backward()
            with torch.no_grad():
                xp = xp + step * xp.grad.sign()
                xp = torch.clamp(xp, x0_t - eps, x0_t + eps)
                xp = torch.clamp(xp, lo_t, hi_t)
            xp = xp.detach()
        xp_np = xp.cpu().numpy()
        pp = _predict_ft(ft_bin, xp_np, device)
        mp = maha.score(xp_np)
        adv_results["pgd5"][str(eps)] = {
            "attack_recall": float((pp.argmax(1) == 1).mean()),
            "mean_entropy": float(predictive_entropy(pp).mean()),
            "maha_flag_rate": float((mp > m_thr).mean()),
        }
        LOG.info("  Adv eps=%.2f | FGSM rec=%.3f maha=%.3f | PGD5 rec=%.3f maha=%.3f",
                 eps,
                 adv_results["fgsm"][str(eps)]["attack_recall"],
                 adv_results["fgsm"][str(eps)]["maha_flag_rate"],
                 adv_results["pgd5"][str(eps)]["attack_recall"],
                 adv_results["pgd5"][str(eps)]["maha_flag_rate"])

    # 3-model telemetry corruption suite.
    rng = np.random.default_rng(42)
    corrupt_scenarios: dict[str, np.ndarray] = {"clean": X_sub}
    for sig in (0.2, 0.5, 1.0):
        xc = X_sub.copy()
        xc[:, vol_cols] += rng.normal(0.0, sig, size=(len(xc), len(vol_cols))).astype(np.float32)
        corrupt_scenarios[f"gauss_noise_{sig}"] = xc
    for s in (0.1, 0.5, 2.0):
        xc = X_sub.copy()
        xc[:, vol_cols] *= s
        corrupt_scenarios[f"scale_{s}"] = xc
    for pm in (0.2, 0.5):
        xc = X_sub.copy()
        mask = rng.random((len(xc), len(vol_cols))) < pm
        tmp = xc[:, vol_cols]
        tmp[mask] = 0.0  # median-imputed standardized value = 0
        xc[:, vol_cols] = tmp
        corrupt_scenarios[f"missing_{pm}"] = xc
    xc = X_sub.copy()
    xc[:, vol_cols] = 0.0
    corrupt_scenarios["zero_volume"] = xc

    corr_out: dict[str, Any] = {"n_test_sample": int(len(X_sub)), "n_volume_cols": len(vol_cols), "scenarios": {}}
    for sname, xs in corrupt_scenarios.items():
        ms = maha.score(xs)
        sc_rec: dict[str, Any] = {"maha_flag_rate": float((ms > m_thr).mean())}
        for mname, fn in [
            ("random_forest_bin", lambda a: rf_bin.predict_proba(a).astype(np.float32)),
            ("lightgbm_bin", lambda a: lgb_bin.predict_proba(a).astype(np.float32)),
            ("ft_transformer_bin", lambda a: _predict_ft(ft_bin, a, device)),
        ]:
            pr = fn(xs)
            sc_rec[mname] = {
                "mcc": float(matthews_corrcoef(y_sub, pr.argmax(1))),
                "mean_entropy": float(predictive_entropy(pr).mean()),
            }
        corr_out["scenarios"][sname] = sc_rec

    results["adversarial_constrained_evasion"] = adv_results
    results["telemetry_corruption_3models"] = corr_out
    _flush()

    del rf_bin, lgb_bin, ft_bin, p_rfb_cal, p_rfb_val, p_rfb_te, p_rfb_unsw
    del p_lgb_cal, p_lgb_val, p_lgb_te, p_lgb_unsw, p_ft_cal, p_ft_te
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Fix #3: Tier-3 Flow-RAG on BEST Tier-1 models (RF & sqrt-LGBM)
    #    200k rare-preserving bank + 100k query sets via exact MPS k-NN
    # ------------------------------------------------------------------
    LOG.info("[6/7] Running Flow-RAG (200k bank, 100k queries) on RF/multi & sqrt-LGBM/multi ...")
    rf_mc = RandomForestClassifier(
        n_estimators=100, max_depth=18, max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )
    rf_mc.fit(Xt["train"], ym_tr)
    p_rfm_val = rf_mc.predict_proba(Xt["validation"]).astype(np.float32)
    p_rfm_te = rf_mc.predict_proba(Xt["test"]).astype(np.float32)
    p_rfm_unk = rf_mc.predict_proba(Xt["unknown_holdout"]).astype(np.float32)

    lgb_sq = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=64,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgb_sq.fit(Xt["train"], ym_tr, sample_weight=_sqrt_weights(ym_tr, len(mc_classes)))
    p_sq_val = lgb_sq.predict_proba(Xt["validation"]).astype(np.float32)
    p_sq_te = lgb_sq.predict_proba(Xt["test"]).astype(np.float32)
    p_sq_unk = lgb_sq.predict_proba(Xt["unknown_holdout"]).astype(np.float32)

    ref_idx = _rare_preserving_idx(ym["train"], max_rows=200_000, seed=42)
    X_ref = Xt["train"][ref_idx]
    y_ref = ym["train"][ref_idx].astype(str)

    iv = _sample_idx(len(Xt["validation"]), 100_000, 42)
    it = _sample_idx(len(Xt["test"]), 100_000, 42)
    iu = _sample_idx(len(Xt["unknown_holdout"]), 100_000, 42)
    iw = _sample_idx(len(X_unsw), 100_000, 42)

    t_knn = time.time()
    rv = _exact_knn_mps(X_ref, y_ref, Xt["validation"][iv], k=15, device=device)
    rt = _exact_knn_mps(X_ref, y_ref, Xt["test"][it], k=15, device=device)
    ru = _exact_knn_mps(X_ref, y_ref, Xt["unknown_holdout"][iu], k=15, device=device)
    rw = _exact_knn_mps(X_ref, y_ref, X_unsw[iw], k=15, device=device)
    knn_sec = time.time() - t_knn
    knn_us = knn_sec / (len(iv) + len(it) + len(iu) + len(iw)) * 1e6

    rag_best: dict[str, Any] = {
        "ref_bank_size": int(len(ref_idx)),
        "query_size_per_split": 100_000,
        "knn_query_us_per_flow_mps": float(knn_us),
        "rag_knn_ood": {
            "heldout_dos_inj": evaluate_rag_ood(rt["mean_distance"], ru["mean_distance"], rv["mean_distance"]),
            "unsw_shift": evaluate_rag_ood(rt["mean_distance"], rw["mean_distance"], rv["mean_distance"]),
        },
        "cascades": {},
    }
    cls_arr = np.array(mc_classes)
    y_te_q = ym["test"][it].astype(str)
    for mname, pv, pt in [("random_forest_multi", p_rfm_val, p_rfm_te), ("lgbm_sqrt_multi", p_sq_val, p_sq_te)]:
        dg = DriftAwareGate.fit(
            max_softmax_probability(pv[iv]),
            (pv[iv].argmax(1) == ym_va[iv]).astype(np.float64),
            maha_val[iv], target_risk=0.01, ood_fpr=0.05,
        )
        accept = dg.decide(max_softmax_probability(pt[it]), maha_te[it])
        defer = ~accept
        t1_pred = cls_arr[pt[it].argmax(1)]
        rag_pred = rt["vote_pred"]
        hybrid = np.where(accept, t1_pred, rag_pred)
        agree = (t1_pred == rag_pred)
        is_err = (t1_pred != y_te_q).astype(int)
        t1_def_acc = float((t1_pred[defer] == y_te_q[defer]).mean()) if defer.any() else 0.0
        rag_def_acc = float((rag_pred[defer] == y_te_q[defer]).mean()) if defer.any() else 0.0
        err_agree = float(is_err[agree].mean()) if agree.any() else 0.0
        err_dis = float(is_err[~agree].mean()) if (~agree).any() else 0.0
        rag_best["cascades"][mname] = {
            "defer_rate": float(defer.mean()),
            "n_deferred": int(defer.sum()),
            "tier1_deferred_acc": t1_def_acc,
            "tier3_rag_deferred_acc": rag_def_acc,
            "deferred_acc_delta": float(rag_def_acc - t1_def_acc),
            "tier1_mcc": float(matthews_corrcoef(y_te_q, t1_pred)),
            "hybrid_cascade_mcc": float(matthews_corrcoef(y_te_q, hybrid)),
            "tier1_macro_f1": float(f1_score(y_te_q, t1_pred, average="macro", zero_division=0)),
            "hybrid_cascade_macro_f1": float(f1_score(y_te_q, hybrid, average="macro", zero_division=0)),
            "err_rate_agree": err_agree,
            "err_rate_disagree": err_dis,
            "disagreement_enrichment": float(err_dis / max(err_agree, 1e-12)),
        }
        LOG.info("  RAG/%s: defer=%.2f%% | def_acc T1=%.3f->RAG=%.3f | MCC %.4f->%.4f | disagree=%.1fx",
                 mname, defer.mean() * 100, t1_def_acc, rag_def_acc,
                 rag_best["cascades"][mname]["tier1_mcc"],
                 rag_best["cascades"][mname]["hybrid_cascade_mcc"],
                 rag_best["cascades"][mname]["disagreement_enrichment"])
    results["flow_rag_on_best_models"] = rag_best
    _flush()

    # Keep Approach A summary numbers for direct comparison with control split (#1).
    aa_ref = {
        "rf_multi": {
            "mcc": float(matthews_corrcoef(ym_te, p_rfm_te.argmax(1))),
            "macro_f1": float(f1_score(ym_te, p_rfm_te.argmax(1), average="macro", zero_division=0)),
            "err_auroc": float(roc_auc_score((p_rfm_te.argmax(1) != ym_te).astype(int), predictive_entropy(p_rfm_te))),
            "ood_entropy_auroc": float(evaluate_ood_separation(predictive_entropy(p_rfm_te), predictive_entropy(p_rfm_unk), predictive_entropy(p_rfm_val))["auroc"]),
            "ood_recall_val5pct": float(evaluate_ood_separation(predictive_entropy(p_rfm_te), predictive_entropy(p_rfm_unk), predictive_entropy(p_rfm_val))["ood_recall_at_val_fpr"]),
            "benign_absorption": float((cls_arr[p_rfm_unk.argmax(1)] == "Benign").mean()),
        },
        "lgbm_sqrt_multi": {
            "mcc": float(matthews_corrcoef(ym_te, p_sq_te.argmax(1))),
            "macro_f1": float(f1_score(ym_te, p_sq_te.argmax(1), average="macro", zero_division=0)),
            "err_auroc": float(roc_auc_score((p_sq_te.argmax(1) != ym_te).astype(int), predictive_entropy(p_sq_te))),
            "ood_entropy_auroc": float(evaluate_ood_separation(predictive_entropy(p_sq_te), predictive_entropy(p_sq_unk), predictive_entropy(p_sq_val))["auroc"]),
            "ood_recall_val5pct": float(evaluate_ood_separation(predictive_entropy(p_sq_te), predictive_entropy(p_sq_unk), predictive_entropy(p_sq_val))["ood_recall_at_val_fpr"]),
            "benign_absorption": float((cls_arr[p_sq_unk.argmax(1)] == "Benign").mean()),
        },
    }
    del rf_mc, lgb_sq, p_rfm_val, p_rfm_te, p_rfm_unk, p_sq_val, p_sq_te, p_sq_unk
    del Xt, maha, X_unsw
    gc.collect()

    # ------------------------------------------------------------------
    # 7. Fix #5a: Reverse cross-dataset transfer (UNSW -> ToN)
    # ------------------------------------------------------------------
    LOG.info("[7a/7] Running reverse transfer NF-UNSW-NB15-v2 -> NF-ToN-IoT-v2 ...")
    X_unsw_raw, yb_unsw, pairs_unsw = _load_unsw_raw(cfg)
    uniq_p = np.sort(np.unique(pairs_unsw))
    rng_u = np.random.default_rng(42)
    rng_u.shuffle(uniq_p)
    n_u = len(uniq_p)
    u_tr_set = set(uniq_p[: int(0.60 * n_u)])
    u_te_set = set(uniq_p[int(0.85 * n_u) :])
    u_tr_m = np.fromiter((p in u_tr_set for p in pairs_unsw), dtype=bool, count=len(pairs_unsw))
    u_te_m = np.fromiter((p in u_te_set for p in pairs_unsw), dtype=bool, count=len(pairs_unsw))
    pipe_u, Xu_tr = fit_transform_train(cfg, X_unsw_raw[u_tr_m])
    Xu_te = transform(cfg, pipe_u, X_unsw_raw[u_te_m])
    yu_tr = yb_unsw[u_tr_m].astype(np.int64)
    yu_te = yb_unsw[u_te_m].astype(np.int64)
    del X_unsw_raw, pairs_unsw
    gc.collect()

    # Transform ToN test sample with UNSW-fitted preprocessor (exact zero-shot reverse).
    X_ton_raw, yb_ton, _, _ = load_bundle_arrays(cfg)
    ton_te_s = transform(cfg, pipe_u, X_ton_raw["test"])
    y_ton_te = yb_ton["test"].astype(np.int64)
    del X_ton_raw, yb_ton
    gc.collect()

    rev_out: dict[str, Any] = {
        "unsw_train_rows": int(len(Xu_tr)),
        "unsw_test_rows": int(len(Xu_te)),
        "ton_test_rows": int(len(ton_te_s)),
        "models": {},
    }
    for mname, clf_u, sw_u in [
        ("random_forest_bin", RandomForestClassifier(n_estimators=100, max_depth=18, max_samples=0.2, class_weight="balanced_subsample", n_jobs=-1, random_state=42), None),
        ("lightgbm_bin", lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1), None),
        ("lightgbm_sqrt_bin", lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, n_jobs=-1, random_state=42, verbose=-1), _sqrt_weights(yu_tr, 2)),
    ]:
        clf_u.fit(Xu_tr, yu_tr, **({"sample_weight": sw_u} if sw_u is not None else {}))
        pu_te = clf_u.predict_proba(Xu_te).astype(np.float32)
        pt_ton = clf_u.predict_proba(ton_te_s).astype(np.float32)
        ent_u = float(predictive_entropy(pu_te).mean())
        ent_t = float(predictive_entropy(pt_ton).mean())
        rev_out["models"][mname] = {
            "unsw_id_mcc": float(matthews_corrcoef(yu_te, pu_te.argmax(1))),
            "unsw_id_auroc": float(roc_auc_score(yu_te, pu_te[:, 1])),
            "ton_zs_mcc": float(matthews_corrcoef(y_ton_te, pt_ton.argmax(1))),
            "ton_zs_macro_f1": float(f1_score(y_ton_te, pt_ton.argmax(1), average="macro", zero_division=0)),
            "ton_zs_auroc": float(roc_auc_score(y_ton_te, pt_ton[:, 1])),
            "unsw_mean_entropy": ent_u,
            "ton_mean_entropy": ent_t,
            "entropy_surge": float(ent_t / max(ent_u, 1e-12)),
        }
        LOG.info("  UNSW->ToN/%s: ID MCC=%.4f | ZS ToN MCC=%.4f AUROC=%.4f ent_surge=%.2fx",
                 mname, rev_out["models"][mname]["unsw_id_mcc"],
                 rev_out["models"][mname]["ton_zs_mcc"],
                 rev_out["models"][mname]["ton_zs_auroc"],
                 rev_out["models"][mname]["entropy_surge"])
    results["reverse_transfer_unsw_to_ton"] = rev_out
    del Xu_tr, Xu_te, ton_te_s
    gc.collect()
    _flush()

    # ------------------------------------------------------------------
    # 8. Fix #1: Matched-size, matched-class-ratio control split vs Approach A
    # ------------------------------------------------------------------
    LOG.info("[7b/7] Building matched-size, matched-class-ratio control split (WITH overlap) ...")
    Xc_raw, yc = _build_matched_control_split(cfg, ym, seed=42)
    pipe_c, Xct_tr = fit_transform_train(cfg, Xc_raw["train"])
    Xct = {"train": Xct_tr}
    for p in Xc_raw:
        if p != "train":
            Xct[p] = transform(cfg, pipe_c, Xc_raw[p])
    del Xc_raw
    gc.collect()

    yc_tr = np.array([mc_idx[str(c)] for c in yc["train"]], dtype=np.int64)
    yc_va = np.array([mc_idx[str(c)] for c in yc["validation"]], dtype=np.int64)
    yc_te = np.array([mc_idx[str(c)] for c in yc["test"]], dtype=np.int64)

    rf_c = RandomForestClassifier(
        n_estimators=100, max_depth=18, max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )
    rf_c.fit(Xct["train"], yc_tr)
    p_rfc_va = rf_c.predict_proba(Xct["validation"]).astype(np.float32)
    p_rfc_te = rf_c.predict_proba(Xct["test"]).astype(np.float32)
    p_rfc_un = rf_c.predict_proba(Xct["unknown_holdout"]).astype(np.float32)

    lgb_c = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=64,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgb_c.fit(Xct["train"], yc_tr, sample_weight=_sqrt_weights(yc_tr, len(mc_classes)))
    p_sqc_va = lgb_c.predict_proba(Xct["validation"]).astype(np.float32)
    p_sqc_te = lgb_c.predict_proba(Xct["test"]).astype(np.float32)
    p_sqc_un = lgb_c.predict_proba(Xct["unknown_holdout"]).astype(np.float32)

    ctrl_res = {
        "rf_multi": {
            "mcc": float(matthews_corrcoef(yc_te, p_rfc_te.argmax(1))),
            "macro_f1": float(f1_score(yc_te, p_rfc_te.argmax(1), average="macro", zero_division=0)),
            "err_auroc": float(roc_auc_score((p_rfc_te.argmax(1) != yc_te).astype(int), predictive_entropy(p_rfc_te))),
            "ood_entropy_auroc": float(evaluate_ood_separation(predictive_entropy(p_rfc_te), predictive_entropy(p_rfc_un), predictive_entropy(p_rfc_va))["auroc"]),
            "ood_recall_val5pct": float(evaluate_ood_separation(predictive_entropy(p_rfc_te), predictive_entropy(p_rfc_un), predictive_entropy(p_rfc_va))["ood_recall_at_val_fpr"]),
            "benign_absorption": float((cls_arr[p_rfc_un.argmax(1)] == "Benign").mean()),
        },
        "lgbm_sqrt_multi": {
            "mcc": float(matthews_corrcoef(yc_te, p_sqc_te.argmax(1))),
            "macro_f1": float(f1_score(yc_te, p_sqc_te.argmax(1), average="macro", zero_division=0)),
            "err_auroc": float(roc_auc_score((p_sqc_te.argmax(1) != yc_te).astype(int), predictive_entropy(p_sqc_te))),
            "ood_entropy_auroc": float(evaluate_ood_separation(predictive_entropy(p_sqc_te), predictive_entropy(p_sqc_un), predictive_entropy(p_sqc_va))["auroc"]),
            "ood_recall_val5pct": float(evaluate_ood_separation(predictive_entropy(p_sqc_te), predictive_entropy(p_sqc_un), predictive_entropy(p_sqc_va))["ood_recall_at_val_fpr"]),
            "benign_absorption": float((cls_arr[p_sqc_un.argmax(1)] == "Benign").mean()),
        },
    }
    results["matched_control_split_vs_approach_a"] = {
        "note": "Exact same train/cal/val/test sizes and per-class counts as Approach A, drawn from full 15.54M known pool WITH the 94 shared host pairs allowed.",
        "approach_a_zero_overlap": aa_ref,
        "control_matched_with_overlap": ctrl_res,
    }
    LOG.info("  Matched Control vs Approach A | RF OOD: %.4f (overlap) vs %.4f (zero-ovlp) | sqrt-LGBM OOD: %.4f vs %.4f",
             ctrl_res["rf_multi"]["ood_entropy_auroc"], aa_ref["rf_multi"]["ood_entropy_auroc"],
             ctrl_res["lgbm_sqrt_multi"]["ood_entropy_auroc"], aa_ref["lgbm_sqrt_multi"]["ood_entropy_auroc"])
    _flush()
    LOG.info("Batch A complete in %.1f min -> %s", (time.time() - t_all) / 60.0, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
