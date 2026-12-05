"""Post-hoc Windows audit for TRUST-DEF (seed 42 full-scale 16.94M run).

Computes all missing / mis-reported post-hoc metrics directly from the saved
Windows full-run models and prediction arrays without retraining:
  1. Windows full-test entropy baselines (raw & temperature-calibrated) + adaptive/attack ECE
  2. Exact multiclass & binary AUROC/AUPRC (macro & weighted OvR)
  3. Top-1/5/10/20% error capture & selective attack-recall/FPR on 3.20M test flows
  4. Held-out (dos + injection) per-family predicted-class breakdown & miss rates
  5. Cross-dataset UNSW transfer audit (entropy surge, error-det AUROC, ECE, deferral rate)
  6. Host-pair cluster bootstrap 95% CIs (500 replicates) on test & unknown holdout
  7. End-to-end Windows efficiency timing (preprocessing + inference + trust scoring + RSS)

Outputs: outputs/metrics/posthoc_windows_audit.json
"""
from __future__ import annotations

import gc
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import scipy
from scipy import sparse
import sklearn
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from trust_def.calibration import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    nll,
)
from trust_def.config_loader import Config
from trust_def.evaluation import detection_metrics
from trust_def.preprocessing import load_pipeline
from trust_def.uncertainty import (
    margin,
    max_softmax_probability,
    predictive_entropy,
)
from trust_def.utils import read_json, write_json

CONFIG_PATH = "configs/nf_ton_iot_v2.yaml"
UNSW_CONFIG_PATH = "configs/nf_unsw_nb15_v2.yaml"
OUT_PATH = Path("outputs/metrics/posthoc_windows_audit.json")
N_BOOT = 500
BOOT_SEED = 42
HIST_BINS = 1000


def _stats(x: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
    }


def _adaptive_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    order = np.argsort(confidences)
    c_sorted = confidences[order]
    y_sorted = correct[order]
    splits = np.array_split(np.arange(len(c_sorted)), n_bins)
    n = len(c_sorted)
    ece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(y_sorted[idx].mean()) - float(c_sorted[idx].mean()))
    return float(ece)


def _positive_class_ece(p_pos: np.ndarray, y_bin: np.ndarray, n_bins: int = 15) -> float:
    ece, _ = expected_calibration_error(p_pos, y_bin.astype(float), n_bins=n_bins)
    return float(ece)


def _topk_error_capture(score: np.ndarray, is_error: np.ndarray, fracs=(0.01, 0.05, 0.10, 0.20)) -> dict[str, Any]:
    n = len(is_error)
    total_err = int(is_error.sum())
    order = np.argsort(-score)
    err_sorted = is_error[order]
    cum_err = np.cumsum(err_sorted)
    out: dict[str, Any] = {}
    for f in fracs:
        k = max(1, int(round(f * n)))
        caught = int(cum_err[k - 1])
        out[f"top_{int(f*100)}pct"] = {
            "n_flagged": k,
            "errors_caught": caught,
            "error_capture_rate": float(caught / total_err) if total_err > 0 else 0.0,
            "precision_in_flagged": float(caught / k),
        }
    return out


def _histogram_auc(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float:
    """Histogram-approximated AUROC from fixed-bin aligned histograms (higher bin index = higher score)."""
    total_pos = float(pos_hist.sum())
    total_neg = float(neg_hist.sum())
    if total_pos == 0 or total_neg == 0:
        return float("nan")
    # For each bin i, positives in bin i beat negatives in bins < i and tie with bin i.
    neg_below = np.concatenate([[0.0], np.cumsum(neg_hist[:-1])])
    wins = (pos_hist * (neg_below + 0.5 * neg_hist)).sum()
    return float(wins / (total_pos * total_neg))


def _group_bootstrap_metrics(
    group_ids: np.ndarray,
    y_true_idx: np.ndarray,
    preds_idx: np.ndarray,
    n_classes: int,
    entropy: np.ndarray,
    is_error: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Exact host-pair cluster bootstrap via pre-aggregated group statistics."""
    uniq, inv = np.unique(group_ids, return_inverse=True)
    n_groups = len(uniq)

    # Pre-aggregate confusion matrix per group: shape (n_groups, n_classes, n_classes)
    flat_cm_idx = inv * (n_classes * n_classes) + y_true_idx * n_classes + preds_idx
    cm_flat = np.bincount(flat_cm_idx, minlength=n_groups * n_classes * n_classes)
    cm_per_group = cm_flat.reshape(n_groups, n_classes, n_classes).astype(np.float64)

    g_n = np.bincount(inv, minlength=n_groups).astype(np.float64)
    g_err = np.bincount(inv, weights=is_error, minlength=n_groups).astype(np.float64)
    g_ent = np.bincount(inv, weights=entropy, minlength=n_groups).astype(np.float64)

    # Histogram of entropy per group for error-detection AUROC CI
    e_min, e_max = float(entropy.min()), float(entropy.max())
    if e_max <= e_min:
        e_max = e_min + 1e-6
    ebins = np.clip(((entropy - e_min) / (e_max - e_min) * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1)
    pos_mask = is_error == 1
    neg_mask = is_error == 0
    pos_hist_g = np.zeros((n_groups, HIST_BINS), dtype=np.float64)
    neg_hist_g = np.zeros((n_groups, HIST_BINS), dtype=np.float64)
    np.add.at(pos_hist_g, (inv[pos_mask], ebins[pos_mask]), 1.0)
    np.add.at(neg_hist_g, (inv[neg_mask], ebins[neg_mask]), 1.0)

    rng = np.random.default_rng(seed)
    macro_f1s = np.empty(n_boot, dtype=np.float64)
    weighted_f1s = np.empty(n_boot, dtype=np.float64)
    mccs = np.empty(n_boot, dtype=np.float64)
    err_rates = np.empty(n_boot, dtype=np.float64)
    mean_ents = np.empty(n_boot, dtype=np.float64)
    err_aurocs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        w = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups)).astype(np.float64)
        tot = float((w * g_n).sum())
        err_rates[b] = float((w * g_err).sum() / tot)
        mean_ents[b] = float((w * g_ent).sum() / tot)

        cm = np.tensordot(w, cm_per_group, axes=(0, 0))
        tp = np.diag(cm)
        row_sum = cm.sum(axis=1)
        col_sum = cm.sum(axis=0)
        denom = 2 * tp + (row_sum - tp) + (col_sum - tp)
        f1 = np.where(denom > 0, (2 * tp) / np.where(denom > 0, denom, 1.0), 0.0)
        present = (row_sum + col_sum) > 0
        macro_f1s[b] = float(f1[present].mean()) if present.any() else 0.0
        weighted_f1s[b] = float((f1 * row_sum).sum() / row_sum.sum())

        # Multiclass Gorodkin MCC from confusion matrix
        c_sum = cm.sum()
        s_diag = tp.sum()
        cov_xy = s_diag * c_sum - float((row_sum * col_sum).sum())
        cov_xx = c_sum * c_sum - float((col_sum * col_sum).sum())
        cov_yy = c_sum * c_sum - float((row_sum * row_sum).sum())
        den_mcc = np.sqrt(cov_xx * cov_yy)
        mccs[b] = float(cov_xy / den_mcc) if den_mcc > 0 else 0.0

        ph = np.tensordot(w, pos_hist_g, axes=(0, 0))
        nh = np.tensordot(w, neg_hist_g, axes=(0, 0))
        err_aurocs[b] = _histogram_auc(ph, nh)

    def _ci(arr: np.ndarray) -> dict[str, float | None]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return {"boot_mean": None, "boot_std": None, "ci95_lo": None, "ci95_hi": None}
        return {
            "boot_mean": float(np.mean(valid)),
            "boot_std": float(np.std(valid)),
            "ci95_lo": float(np.quantile(valid, 0.025)),
            "ci95_hi": float(np.quantile(valid, 0.975)),
        }

    return {
        "n_groups": int(n_groups),
        "n_boot": int(n_boot),
        "macro_f1": _ci(macro_f1s),
        "weighted_f1": _ci(weighted_f1s),
        "mcc": _ci(mccs),
        "error_rate": _ci(err_rates),
        "mean_entropy": _ci(mean_ents),
        "error_detection_auroc_entropy": _ci(err_aurocs),
    }


def _group_bootstrap_unknown(
    group_known: np.ndarray,
    score_known: np.ndarray,
    group_unk: np.ndarray,
    score_unk: np.ndarray,
    thr: float,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    s_min = float(min(score_known.min(), score_unk.min()))
    s_max = float(max(score_known.max(), score_unk.max()))
    if s_max <= s_min:
        s_max = s_min + 1e-6

    uk, inv_k = np.unique(group_known, return_inverse=True)
    uu, inv_u = np.unique(group_unk, return_inverse=True)
    nk, nu = len(uk), len(uu)

    kbins = np.clip(((score_known - s_min) / (s_max - s_min) * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1)
    ubins = np.clip(((score_unk - s_min) / (s_max - s_min) * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1)

    k_hist_g = np.zeros((nk, HIST_BINS), dtype=np.float64)
    u_hist_g = np.zeros((nu, HIST_BINS), dtype=np.float64)
    np.add.at(k_hist_g, (inv_k, kbins), 1.0)
    np.add.at(u_hist_g, (inv_u, ubins), 1.0)

    k_n = np.bincount(inv_k, minlength=nk).astype(np.float64)
    k_fp = np.bincount(inv_k, weights=(score_known > thr).astype(np.float64), minlength=nk).astype(np.float64)
    u_n = np.bincount(inv_u, minlength=nu).astype(np.float64)
    u_tp = np.bincount(inv_u, weights=(score_unk > thr).astype(np.float64), minlength=nu).astype(np.float64)

    rng = np.random.default_rng(seed)
    aurocs = np.empty(n_boot, dtype=np.float64)
    recalls = np.empty(n_boot, dtype=np.float64)
    fprs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        wk = rng.multinomial(nk, np.full(nk, 1.0 / nk)).astype(np.float64)
        wu = rng.multinomial(nu, np.full(nu, 1.0 / nu)).astype(np.float64)
        kh = np.tensordot(wk, k_hist_g, axes=(0, 0))
        uh = np.tensordot(wu, u_hist_g, axes=(0, 0))
        aurocs[b] = _histogram_auc(uh, kh)
        recalls[b] = float((wu * u_tp).sum() / (wu * u_n).sum())
        fprs[b] = float((wk * k_fp).sum() / (wk * k_n).sum())

    def _ci(arr: np.ndarray) -> dict[str, float]:
        return {
            "boot_mean": float(np.mean(arr)),
            "boot_std": float(np.std(arr)),
            "ci95_lo": float(np.quantile(arr, 0.025)),
            "ci95_hi": float(np.quantile(arr, 0.975)),
        }

    return {
        "n_known_groups": int(nk),
        "n_unknown_groups": int(nu),
        "unknown_auroc_entropy": _ci(aurocs),
        "unknown_recall_at_val_5pct_fpr": _ci(recalls),
        "known_fpr_at_val_5pct_fpr": _ci(fprs),
    }


def _union_group_bootstrap_unknown(
    group_known: np.ndarray,
    ent_known: np.ndarray,
    msp_known: np.ndarray,
    thr_ent: float,
    thr_msp: float,
    group_unk: np.ndarray,
    ent_unk: np.ndarray,
    msp_unk: np.ndarray,
    methodology: str,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Host-pair cluster bootstrap resampling jointly over the union of known + unknown pairs."""
    uk_raw = np.unique(group_known)
    uu_raw = np.unique(group_unk)
    union_ids = np.unique(np.concatenate([uk_raw, uu_raw]))
    n_union = len(union_ids)
    n_shared = int(len(np.intersect1d(uk_raw, uu_raw)))

    # Map known and unknown groups into unified 0..n_union-1 coordinates
    inv_k = np.searchsorted(union_ids, group_known)
    inv_u = np.searchsorted(union_ids, group_unk)

    def _build_hists(s_k: np.ndarray, s_u: np.ndarray):
        s_min = float(min(s_k.min(), s_u.min()))
        s_max = float(max(s_k.max(), s_u.max()))
        if s_max <= s_min:
            s_max = s_min + 1e-6
        kb = np.clip(((s_k - s_min) / (s_max - s_min) * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1)
        ub = np.clip(((s_u - s_min) / (s_max - s_min) * (HIST_BINS - 1)).astype(np.int64), 0, HIST_BINS - 1)
        kh = np.zeros((n_union, HIST_BINS), dtype=np.float64)
        uh = np.zeros((n_union, HIST_BINS), dtype=np.float64)
        np.add.at(kh, (inv_k, kb), 1.0)
        np.add.at(uh, (inv_u, ub), 1.0)
        return kh, uh

    kh_ent, uh_ent = _build_hists(ent_known, ent_unk)
    kh_msp, uh_msp = _build_hists(msp_known, msp_unk)

    k_n = np.bincount(inv_k, minlength=n_union).astype(np.float64)
    u_n = np.bincount(inv_u, minlength=n_union).astype(np.float64)
    k_fp_ent = np.bincount(inv_k, weights=(ent_known > thr_ent).astype(np.float64), minlength=n_union).astype(np.float64)
    u_tp_ent = np.bincount(inv_u, weights=(ent_unk > thr_ent).astype(np.float64), minlength=n_union).astype(np.float64)
    k_fp_msp = np.bincount(inv_k, weights=(msp_known > thr_msp).astype(np.float64), minlength=n_union).astype(np.float64)
    u_tp_msp = np.bincount(inv_u, weights=(msp_unk > thr_msp).astype(np.float64), minlength=n_union).astype(np.float64)

    rng = np.random.default_rng(seed)
    auc_ent = np.empty(n_boot, dtype=np.float64)
    auc_msp = np.empty(n_boot, dtype=np.float64)
    rec_ent = np.empty(n_boot, dtype=np.float64)
    fpr_ent = np.empty(n_boot, dtype=np.float64)
    rec_msp = np.empty(n_boot, dtype=np.float64)
    fpr_msp = np.empty(n_boot, dtype=np.float64)

    probs_u = np.full(n_union, 1.0 / n_union)
    for b in range(n_boot):
        w = rng.multinomial(n_union, probs_u).astype(np.float64)
        denom_u = float((w * u_n).sum())
        denom_k = float((w * k_n).sum())
        auc_ent[b] = _histogram_auc(np.tensordot(w, uh_ent, axes=(0, 0)), np.tensordot(w, kh_ent, axes=(0, 0)))
        auc_msp[b] = _histogram_auc(np.tensordot(w, uh_msp, axes=(0, 0)), np.tensordot(w, kh_msp, axes=(0, 0)))
        rec_ent[b] = float((w * u_tp_ent).sum() / denom_u) if denom_u > 0 else float("nan")
        fpr_ent[b] = float((w * k_fp_ent).sum() / denom_k) if denom_k > 0 else float("nan")
        rec_msp[b] = float((w * u_tp_msp).sum() / denom_u) if denom_u > 0 else float("nan")
        fpr_msp[b] = float((w * k_fp_msp).sum() / denom_k) if denom_k > 0 else float("nan")

    def _ci(arr: np.ndarray) -> dict[str, float | None]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return {"boot_mean": None, "boot_std": None, "ci95_lo": None, "ci95_hi": None}
        return {
            "boot_mean": float(np.mean(valid)),
            "boot_std": float(np.std(valid)),
            "ci95_lo": float(np.quantile(valid, 0.025)),
            "ci95_hi": float(np.quantile(valid, 0.975)),
        }

    return {
        "bootstrap_methodology": methodology,
        "n_boot": int(n_boot),
        "n_known_groups": int(len(uk_raw)),
        "n_unknown_groups": int(len(uu_raw)),
        "n_union_groups": int(n_union),
        "n_shared_known_unknown_groups": n_shared,
        "n_known_flows": int(len(ent_known)),
        "n_unknown_flows": int(len(ent_unk)),
        "unknown_auroc_entropy": _ci(auc_ent),
        "unknown_auroc_1m_msp": _ci(auc_msp),
        "unknown_recall_at_val_5pct_fpr_entropy": _ci(rec_ent),
        "known_fpr_at_val_5pct_fpr_entropy": _ci(fpr_ent),
        "unknown_recall_at_val_5pct_fpr_1m_msp": _ci(rec_msp),
        "known_fpr_at_val_5pct_fpr_1m_msp": _ci(fpr_msp),
    }


def _exact_weighted_aurocs_from_weights(
    s_known: np.ndarray,
    s_unk: np.ndarray,
    inv_k: np.ndarray,
    inv_u: np.ndarray,
    weights_mat: np.ndarray,
) -> np.ndarray:
    """Exact tie-aware Mann-Whitney AUROC across bootstrap group-weight matrix W (n_groups, n_boot)."""
    n_groups, n_boot = weights_mat.shape
    scores = np.concatenate([s_known, s_unk])
    uniq_s, blk_id = np.unique(scores, return_inverse=True)
    n_blocks = len(uniq_s)
    n_k = len(s_known)

    u_neg = sparse.coo_matrix(
        (np.ones(n_k, dtype=np.float64), (blk_id[:n_k], inv_k)),
        shape=(n_blocks, n_groups),
    ).tocsr()
    u_pos = sparse.coo_matrix(
        (np.ones(len(s_unk), dtype=np.float64), (blk_id[n_k:], inv_u)),
        shape=(n_blocks, n_groups),
    ).tocsr()

    aucs = np.empty(n_boot, dtype=np.float64)
    batch = max(1, min(50, 20_000_000 // max(n_blocks, 1)))
    for i in range(0, n_boot, batch):
        wc = weights_mat[:, i : i + batch]
        p_mat = u_pos @ wc
        n_mat = u_neg @ wc
        c_neg = np.cumsum(n_mat, axis=0) - n_mat
        tot_p = p_mat.sum(axis=0)
        tot_n = n_mat.sum(axis=0)
        den = tot_p * tot_n
        num = np.sum(p_mat * (c_neg + 0.5 * n_mat), axis=0)
        aucs[i : i + batch] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    del u_neg, u_pos, uniq_s, blk_id, scores
    gc.collect()
    return aucs


def _stratified_group_bootstrap_unknown(
    group_known: np.ndarray,
    ent_known: np.ndarray,
    msp_known: np.ndarray,
    thr_ent: float,
    thr_msp: float,
    group_unk: np.ndarray,
    ent_unk: np.ndarray,
    msp_unk: np.ndarray,
    methodology: str,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Three-stratum host-pair cluster bootstrap with exact unquantized tie-aware AUROC.

    Strata preserve exact sample composition per replicate while keeping shared-pair
    weights identical across known and unknown observations:
      1. shared_ids: resampled jointly with Multinomial(n_shared, 1/n_shared)
      2. known_only_ids: resampled independently with Multinomial(n_known_only, 1/n_known_only)
      3. unk_only_ids: resampled independently with Multinomial(n_unk_only, 1/n_unk_only)
    When n_shared == 0 (strictly disjoint evaluation), strata 2 and 3 reduce to
    independent resamples preserving both exact group counts.
    """
    uk_raw = np.unique(group_known)
    uu_raw = np.unique(group_unk)
    shared_ids = np.intersect1d(uk_raw, uu_raw)
    known_only_ids = np.setdiff1d(uk_raw, shared_ids)
    unk_only_ids = np.setdiff1d(uu_raw, shared_ids)

    n_shared = int(len(shared_ids))
    n_known_only = int(len(known_only_ids))
    n_unk_only = int(len(unk_only_ids))

    union_ids = np.concatenate([shared_ids, known_only_ids, unk_only_ids])
    n_union = len(union_ids)
    sort_ord = np.argsort(union_ids)
    union_sorted = union_ids[sort_ord]

    inv_k = sort_ord[np.searchsorted(union_sorted, group_known)]
    inv_u = sort_ord[np.searchsorted(union_sorted, group_unk)]

    rng = np.random.default_rng(seed)
    weights_mat = np.zeros((n_union, n_boot), dtype=np.float64)
    if n_shared > 0:
        weights_mat[:n_shared, :] = rng.multinomial(
            n_shared, np.full(n_shared, 1.0 / n_shared), size=n_boot
        ).T
    if n_known_only > 0:
        weights_mat[n_shared : n_shared + n_known_only, :] = rng.multinomial(
            n_known_only, np.full(n_known_only, 1.0 / n_known_only), size=n_boot
        ).T
    if n_unk_only > 0:
        weights_mat[n_shared + n_known_only :, :] = rng.multinomial(
            n_unk_only, np.full(n_unk_only, 1.0 / n_unk_only), size=n_boot
        ).T

    auc_ent = _exact_weighted_aurocs_from_weights(ent_known, ent_unk, inv_k, inv_u, weights_mat)
    auc_msp = _exact_weighted_aurocs_from_weights(msp_known, msp_unk, inv_k, inv_u, weights_mat)

    k_n = np.bincount(inv_k, minlength=n_union).astype(np.float64)
    u_n = np.bincount(inv_u, minlength=n_union).astype(np.float64)
    k_fp_ent = np.bincount(inv_k, weights=(ent_known > thr_ent).astype(np.float64), minlength=n_union).astype(np.float64)
    u_tp_ent = np.bincount(inv_u, weights=(ent_unk > thr_ent).astype(np.float64), minlength=n_union).astype(np.float64)
    k_fp_msp = np.bincount(inv_k, weights=(msp_known > thr_msp).astype(np.float64), minlength=n_union).astype(np.float64)
    u_tp_msp = np.bincount(inv_u, weights=(msp_unk > thr_msp).astype(np.float64), minlength=n_union).astype(np.float64)

    denom_u = weights_mat.T @ u_n
    denom_k = weights_mat.T @ k_n
    rec_ent = np.where(denom_u > 0, (weights_mat.T @ u_tp_ent) / np.where(denom_u > 0, denom_u, 1.0), np.nan)
    fpr_ent = np.where(denom_k > 0, (weights_mat.T @ k_fp_ent) / np.where(denom_k > 0, denom_k, 1.0), np.nan)
    rec_msp = np.where(denom_u > 0, (weights_mat.T @ u_tp_msp) / np.where(denom_u > 0, denom_u, 1.0), np.nan)
    fpr_msp = np.where(denom_k > 0, (weights_mat.T @ k_fp_msp) / np.where(denom_k > 0, denom_k, 1.0), np.nan)

    def _ci(arr: np.ndarray) -> dict[str, float | None]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return {"boot_mean": None, "boot_std": None, "ci95_lo": None, "ci95_hi": None}
        return {
            "boot_mean": float(np.mean(valid)),
            "boot_std": float(np.std(valid)),
            "ci95_lo": float(np.quantile(valid, 0.025)),
            "ci95_hi": float(np.quantile(valid, 0.975)),
        }

    return {
        "bootstrap_methodology": methodology,
        "auroc_method": "exact_tie_aware_mann_whitney_unquantized",
        "n_boot": int(n_boot),
        "n_known_groups": int(len(uk_raw)),
        "n_unknown_groups": int(len(uu_raw)),
        "n_union_groups": int(n_union),
        "strata": {
            "n_shared_groups": n_shared,
            "n_known_only_groups": n_known_only,
            "n_unknown_only_groups": n_unk_only,
        },
        "n_known_flows": int(len(ent_known)),
        "n_unknown_flows": int(len(ent_unk)),
        "unknown_auroc_entropy": _ci(auc_ent),
        "unknown_auroc_1m_msp": _ci(auc_msp),
        "unknown_recall_at_val_5pct_fpr_entropy": _ci(rec_ent),
        "known_fpr_at_val_5pct_fpr_entropy": _ci(fpr_ent),
        "unknown_recall_at_val_5pct_fpr_1m_msp": _ci(rec_msp),
        "known_fpr_at_val_5pct_fpr_1m_msp": _ci(fpr_msp),
    }


def _tie_safe_validation_1pct_risk(
    msp_val: np.ndarray,
    corr_val: np.ndarray,
    msp_test: np.ndarray,
    correct_test: np.ndarray,
    risk_bound: float = 0.01,
) -> dict[str, Any]:
    """Audit tie sensitivity at the 1% validation risk boundary under MSP >= tau."""
    ord_v = np.argsort(-msp_val, kind="mergesort")
    sorted_msp = msp_val[ord_v]
    cum_corr = np.cumsum(corr_val[ord_v])
    cum_n = np.arange(1, len(corr_val) + 1)
    risk_v = 1.0 - cum_corr / cum_n

    ok_v = np.where(risk_v <= risk_bound)[0]
    if len(ok_v):
        k_v = int(ok_v.max())
        tau_rank = float(sorted_msp[k_v])
        val_mask_rank = msp_val >= tau_rank
        val_cov_rank_rule = float(val_mask_rank.mean())
        val_risk_rank_rule = float(1.0 - corr_val[val_mask_rank].mean()) if val_mask_rank.any() else None
        n_ties_rank = int((msp_val == tau_rank).sum())
    else:
        tau_rank, val_cov_rank_rule, val_risk_rank_rule, n_ties_rank = 1.01, 0.0, None, 0

    # Unique descending MSP cutoffs: at block_ends, (msp >= tau) includes the entire tied block
    block_ends = np.flatnonzero(np.r_[sorted_msp[:-1] != sorted_msp[1:], True])
    block_risks = risk_v[block_ends]
    ok_blocks = np.where(block_risks <= risk_bound)[0]
    if len(ok_blocks):
        best_end = int(block_ends[ok_blocks.max()])
        tau_safe = float(sorted_msp[best_end])
        val_mask_safe = msp_val >= tau_safe
        val_cov_safe = float(val_mask_safe.mean())
        val_risk_safe = float(1.0 - corr_val[val_mask_safe].mean())
        n_ties_safe = int((msp_val == tau_safe).sum())
    else:
        tau_safe, val_cov_safe, val_risk_safe, n_ties_safe = 1.01, 0.0, None, 0

    test_mask_safe = msp_test >= tau_safe
    return {
        "rank_tau_val_msp": tau_rank,
        "n_val_ties_at_rank_tau": n_ties_rank,
        "val_coverage_at_rank_tau_ge": val_cov_rank_rule,
        "val_risk_at_rank_tau_ge": val_risk_rank_rule,
        "tie_violates_1pct_risk": bool(val_risk_rank_rule is not None and val_risk_rank_rule > risk_bound),
        "tie_safe_tau_val_msp": tau_safe,
        "n_val_ties_at_tie_safe_tau": n_ties_safe,
        "tie_safe_val_coverage": val_cov_safe,
        "tie_safe_val_risk": val_risk_safe,
        "tie_safe_test_coverage": float(test_mask_safe.mean()),
        "tie_safe_test_risk": float(1.0 - correct_test[test_mask_safe].mean()) if test_mask_safe.any() else None,
    }


def _load_host_pairs_and_batch(config: Config, test_idx: np.ndarray, unk_idx: np.ndarray, batch_size: int = 50000):
    """Chunked low-memory read of host-pair IDs (all splits for overlap check) and 50k raw batch."""
    t0 = time.perf_counter()
    csv_path = config.raw_csv_path()
    n_rows = 16940496
    splits = np.load(config.path("manifests_dir") / f"splits_{config['dataset']['name']}.npz")

    part_names = ("train", "calibration", "validation", "test", "unknown_holdout")
    row_part = np.full(n_rows, -1, dtype=np.int8)
    for pid, pname in enumerate(part_names):
        row_part[splits[pname]] = pid

    slot_map = np.full(n_rows, -1, dtype=np.int32)
    n_test = len(test_idx)
    slot_map[test_idx] = np.arange(n_test, dtype=np.int32)
    slot_map[unk_idx] = n_test + np.arange(len(unk_idx), dtype=np.int32)

    pair_to_id: dict[str, int] = {}
    all_codes = np.empty(n_test + len(unk_idx), dtype=np.int32)
    part_pair_sets: dict[str, set[str]] = {p: set() for p in part_names}
    unk_pair_strings = np.empty(len(unk_idx), dtype=object)
    unk_slot = np.full(n_rows, -1, dtype=np.int32)
    unk_slot[unk_idx] = np.arange(len(unk_idx), dtype=np.int32)

    offset = 0
    for chunk in pd.read_csv(csv_path, usecols=["IPV4_SRC_ADDR", "IPV4_DST_ADDR"], chunksize=1_000_000, low_memory=False):
        m = len(chunk)
        pairs_arr = (
            chunk["IPV4_SRC_ADDR"].astype(str) + "|" + chunk["IPV4_DST_ADDR"].astype(str)
        ).to_numpy()

        pids = row_part[offset : offset + m]
        for pid, pname in enumerate(part_names):
            pm = pids == pid
            if pm.any():
                part_pair_sets[pname].update(pairs_arr[pm].tolist())

        us = unk_slot[offset : offset + m]
        um = us >= 0
        if um.any():
            unk_pair_strings[us[um]] = pairs_arr[um]

        slots = slot_map[offset : offset + m]
        mask = slots >= 0
        if mask.any():
            sub_pairs = pairs_arr[mask]
            uniq_p, inv_p = np.unique(sub_pairs, return_inverse=True)
            local_gids = np.array(
                [pair_to_id.setdefault(p, len(pair_to_id)) for p in uniq_p.tolist()],
                dtype=np.int32,
            )
            all_codes[slots[mask]] = local_gids[inv_p]
        offset += m

    del slot_map, row_part, unk_slot
    gc.collect()
    test_groups = all_codes[:n_test]
    unk_groups = all_codes[n_test:]

    all_known_pairs = (
        part_pair_sets["train"]
        | part_pair_sets["calibration"]
        | part_pair_sets["validation"]
        | part_pair_sets["test"]
    )
    ov_any = part_pair_sets["unknown_holdout"] & all_known_pairs
    unk_counts = pd.Series(unk_pair_strings).value_counts().to_dict()
    disjoint_mask = np.array([p not in ov_any for p in unk_pair_strings], dtype=bool)
    per_part_ov = {}
    for p in ("train", "calibration", "validation", "test"):
        ov_p = part_pair_sets["unknown_holdout"] & part_pair_sets[p]
        per_part_ov[p] = {
            "pairs": len(ov_p),
            "flows": int(sum(unk_counts[x] for x in ov_p)),
        }
    overlap_summary = {
        "total_unknown_pairs": len(part_pair_sets["unknown_holdout"]),
        "total_unknown_flows": int(len(unk_idx)),
        "overlap_with_any_known_pairs": len(ov_any),
        "overlap_with_any_known_flows": int((~disjoint_mask).sum()),
        "overlap_with_any_known_pct": float((~disjoint_mask).mean() * 100.0),
        "strictly_disjoint_pairs": len(part_pair_sets["unknown_holdout"] - all_known_pairs),
        "strictly_disjoint_flows": int(disjoint_mask.sum()),
        "strictly_disjoint_pct": float(disjoint_mask.mean() * 100.0),
        "per_partition_overlap": per_part_ov,
    }

    # 2. Read only up to the 50,000th sorted test row for raw_batch
    sorted_first = np.sort(test_idx)[:batch_size]
    max_row = int(sorted_first[-1]) + 1
    df_batch = pd.read_csv(csv_path, usecols=config.model_features, nrows=max_row, low_memory=False)
    fi32 = np.finfo(np.float32)
    raw_batch = np.clip(
        df_batch[config.model_features].iloc[sorted_first].to_numpy(dtype="float64"),
        float(fi32.min),
        float(fi32.max),
    ).astype("float32")
    del df_batch
    gc.collect()

    elapsed = time.perf_counter() - t0
    print(f"[CSV pass] Done in {elapsed:.1f}s; unique test/holdout pairs={len(pair_to_id):,}; batch={raw_batch.shape}", flush=True)
    return test_groups, unk_groups, raw_batch, disjoint_mask, overlap_summary


def main() -> None:
    t_start = time.perf_counter()
    config = Config.load(CONFIG_PATH)
    unsw_cfg = Config.load(UNSW_CONFIG_PATH)
    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json")

    # Get reference test/unknown indices + multiclass unknown labels
    mc_rf_run = next(r for r in manifest["runs"] if r["model"] == "random_forest" and r["task"] == "multiclass")
    with np.load(mc_rf_run["partitions"]["test"], allow_pickle=False) as d:
        ref_test_idx = d["index"]
    with np.load(mc_rf_run["partitions"]["unknown_holdout"], allow_pickle=False) as d:
        ref_unk_idx = d["index"]
        unk_family_labels = d["y_true"].astype(str)

    test_groups, unk_groups, raw_batch, unk_disjoint_mask, overlap_summary = _load_host_pairs_and_batch(
        config, ref_test_idx, ref_unk_idx, batch_size=50000
    )

    seeds = sorted({int(r["seed"]) for r in manifest["runs"]})
    out: dict[str, Any] = {
        "metadata": {
            "dataset": config["dataset"]["name"],
            "seed": config.primary_seed,
            "seeds": seeds,
            "n_test": int(len(ref_test_idx)),
            "n_unknown_holdout": int(len(ref_unk_idx)),
            "n_boot": N_BOOT,
            "entropy_unit": "nats (natural log)",
            "unknown_holdout_host_pair_overlap": overlap_summary,
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count_logical": os.cpu_count(),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                "python": sys.version.split()[0],
                "sklearn": sklearn.__version__,
                "lightgbm": lgb.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
            },
        },
        "in_distribution_test": [],
        "unknown_holdout_breakdown": [],
        "cross_dataset_unsw": [],
        "efficiency_windows": {},
    }

    cal_json = read_json(config.path("metrics_dir") / f"calibration_{config['dataset']['name']}.json")
    det_json = read_json(config.path("metrics_dir") / f"detection_{config['dataset']['name']}_test.json")
    unc_json = read_json(config.path("metrics_dir") / f"uncertainty_{config['dataset']['name']}_test.json")

    cal_lookup = {(m["model"], m["task"], int(m["seed"])): m for m in cal_json["models"]}
    det_lookup = {(m["model"], m["task"], int(m["seed"])): m for m in det_json["models"]}
    unc_lookup = {(m["model"], m["task"], int(m["seed"])): m for m in unc_json["models"]}

    temperatures: dict[tuple[str, str, int], float] = {}
    val_thresholds: dict[tuple[str, str, int], dict[str, float]] = {}
    ton_raw_entropy_means: dict[tuple[str, str, int], float] = {}

    # ------------------------------------------------------------------
    # 1-4. In-distribution test, calibration extras, error capture, CIs, unknown holdout
    # ------------------------------------------------------------------
    for art in manifest["runs"]:
        model_name = art["model"]
        task = art["task"]
        seed = int(art["seed"])
        classes = art["classes"]
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        print(f"[Audit] Processing {model_name}/{task}/seed{seed}...", flush=True)

        with np.load(art["partitions"]["validation"], allow_pickle=False) as d:
            p_val, preds_val, y_val = d["proba"].astype(np.float64), d["preds"].astype(str), d["y_true"].astype(str)
        with np.load(art["partitions"]["test"], allow_pickle=False) as d:
            p_test, preds_test, y_test, idx_test = (
                d["proba"].astype(np.float64),
                d["preds"].astype(str),
                d["y_true"].astype(str),
                d["index"],
            )
        with np.load(art["partitions"]["unknown_holdout"], allow_pickle=False) as d:
            p_unk, preds_unk, idx_unk = (
                d["proba"].astype(np.float64),
                d["preds"].astype(str),
                d["index"],
            )

        assert np.array_equal(idx_test, ref_test_idx), "Test index mismatch"
        assert np.array_equal(idx_unk, ref_unk_idx), "Unknown index mismatch"

        y_test_idx = np.array([cls_to_idx[c] for c in y_test], dtype=np.int64)
        preds_test_idx = np.array([cls_to_idx[c] for c in preds_test], dtype=np.int64)

        T = float(cal_lookup[(model_name, task, seed)]["temperature"])
        temperatures[(model_name, task, seed)] = T
        p_test_cal = apply_temperature(p_test, T)

        ent_raw = predictive_entropy(p_test)
        ent_cal = predictive_entropy(p_test_cal)
        ton_raw_entropy_means[(model_name, task, seed)] = float(ent_raw.mean())

        # Calibration extras (standard ECE, adaptive ECE, positive-class ECE for binary)
        correct_test = (preds_test == y_test).astype(np.float64)
        ece_raw, _ = expected_calibration_error(p_test.max(axis=1), correct_test, 15)
        ece_cal, _ = expected_calibration_error(p_test_cal.max(axis=1), correct_test, 15)
        aece_raw = _adaptive_ece(p_test.max(axis=1), correct_test, 15)
        aece_cal = _adaptive_ece(p_test_cal.max(axis=1), correct_test, 15)

        cal_info: dict[str, Any] = {
            "temperature": float(T),
            "ece_uncal": float(ece_raw),
            "ece_cal": float(ece_cal),
            "adaptive_ece_uncal": float(aece_raw),
            "adaptive_ece_cal": float(aece_cal),
            "nll_uncal": nll(p_test, y_test_idx),
            "nll_cal": nll(p_test_cal, y_test_idx),
            "brier_uncal": brier_score(p_test, y_test_idx, len(classes)),
            "brier_cal": brier_score(p_test_cal, y_test_idx, len(classes)),
        }
        if task == "binary":
            pos_i = classes.index("1")
            y_bin = (y_test == "1").astype(np.int64)
            cal_info["positive_class_ece_uncal"] = _positive_class_ece(p_test[:, pos_i], y_bin, 15)
            cal_info["positive_class_ece_cal"] = _positive_class_ece(p_test_cal[:, pos_i], y_bin, 15)

        # Detection AUROC/AUPRC (reuse committed macro OvR + add weighted OvR for multiclass)
        dmet = det_lookup[(model_name, task, seed)]["metrics"]
        auc_info: dict[str, Any] = {}
        if task == "binary":
            auc_info["auroc"] = float(dmet["auroc"])
            auc_info["auprc"] = float(dmet["auprc"])
        else:
            present = [c for c in classes if np.any(y_test == c)]
            y_oh = np.stack([(y_test == c).astype(int) for c in present], axis=1)
            cols = [classes.index(c) for c in present]
            auc_info["auroc_macro_ovr"] = float(dmet["auroc_macro_ovr"])
            auc_info["auroc_weighted_ovr"] = float(roc_auc_score(y_oh, p_test[:, cols], average="weighted", multi_class="ovr"))
            auc_info["auprc_macro_ovr"] = float(dmet["auprc_macro_ovr"])
            auc_info["auprc_weighted_ovr"] = float(average_precision_score(y_oh, p_test[:, cols], average="weighted"))

        # Error capture & top-k%
        is_err = (preds_test != y_test).astype(np.int64)
        neg_msp = -max_softmax_probability(p_test)
        ed = unc_lookup[(model_name, task, seed)]["error_detection"]
        err_info = {
            "n_errors": int(is_err.sum()),
            "error_rate": float(is_err.mean()),
            "entropy_auroc": float(ed["entropy"]["auroc"]),
            "entropy_auprc": float(ed["entropy"]["auprc"]),
            "neg_msp_auroc": float(ed["neg_msp"]["auroc"]),
            "neg_msp_auprc": float(ed["neg_msp"]["auprc"]),
            "neg_margin_auroc": float(ed["neg_margin"]["auroc"]),
            "neg_margin_auprc": float(ed["neg_margin"]["auprc"]),
            "topk_capture_entropy": _topk_error_capture(ent_raw, is_err),
            "topk_capture_neg_msp": _topk_error_capture(neg_msp, is_err),
        }

        # Selective attack recall / benign FPR at 80% and 95% coverage (by MSP)
        msp_test = max_softmax_probability(p_test)
        order_msp = np.argsort(-msp_test)
        sel_extras: dict[str, Any] = {}
        benign_label = "0" if task == "binary" else "Benign"
        for cov in (0.80, 0.95):
            k = int(round(cov * len(y_test)))
            acc_idx = order_msp[:k]
            y_acc = y_test[acc_idx]
            p_acc = preds_test[acc_idx]
            is_atk_acc = y_acc != benign_label
            is_ben_acc = y_acc == benign_label
            sel_extras[f"cov_{int(cov*100)}pct"] = {
                "accepted_error_rate": float((p_acc != y_acc).mean()),
                "accepted_any_attack_recall": float((p_acc[is_atk_acc] != benign_label).mean()) if is_atk_acc.any() else None,
                "accepted_exact_attack_recall": float((p_acc[is_atk_acc] == y_acc[is_atk_acc]).mean()) if is_atk_acc.any() else None,
                "accepted_benign_fpr": float((p_acc[is_ben_acc] != benign_label).mean()) if is_ben_acc.any() else None,
            }

        # Validation-calibrated <=1% risk operating point applied untouched to test
        msp_val = max_softmax_probability(p_val)
        corr_val = (preds_val == y_val).astype(np.float64)
        ord_v = np.argsort(-msp_val)
        risk_v = 1.0 - np.cumsum(corr_val[ord_v]) / np.arange(1, len(corr_val) + 1)
        ok_v = np.where(risk_v <= 0.01)[0]
        if len(ok_v):
            k_v = int(ok_v.max())
            tau_val = float(msp_val[ord_v[k_v]])
            val_cov = float((k_v + 1) / len(corr_val))
            val_r = float(risk_v[k_v])
        else:
            tau_val, val_cov, val_r = 1.01, 0.0, None
        acc_mask = msp_test >= tau_val
        sel_extras["validation_calibrated_1pct_risk"] = {
            "tau_val_msp": tau_val,
            "val_coverage": val_cov,
            "val_risk": val_r,
            "test_coverage": float(acc_mask.mean()),
            "test_risk": float(1.0 - correct_test[acc_mask].mean()) if acc_mask.any() else None,
        }
        sel_extras["validation_calibrated_1pct_risk_tie_safe"] = _tie_safe_validation_1pct_risk(
            msp_val, corr_val, msp_test, correct_test, risk_bound=0.01
        )

        # Group bootstrap CIs on test
        boot_test = _group_bootstrap_metrics(
            test_groups, y_test_idx, preds_test_idx, len(classes), ent_raw, is_err.astype(np.float64)
        )

        out["in_distribution_test"].append({
            "model": model_name,
            "task": task,
            "seed": seed,
            "entropy_raw": _stats(ent_raw),
            "entropy_calibrated": _stats(ent_cal),
            "calibration": cal_info,
            "auc": auc_info,
            "error_detection": err_info,
            "selective_extras": sel_extras,
            "group_bootstrap_95ci": boot_test,
        })

        # Unknown holdout breakdown per family (dos vs injection)
        ent_val = predictive_entropy(p_val)
        msp_val_ood = 1.0 - max_softmax_probability(p_val)
        thr_ent = float(np.quantile(ent_val, 0.95))
        thr_msp = float(np.quantile(msp_val_ood, 0.95))
        val_thresholds[(model_name, task, seed)] = {"entropy_5pct_val": thr_ent, "one_minus_msp_5pct_val": thr_msp}

        ent_unk = predictive_entropy(p_unk)
        msp_unk_ood = 1.0 - max_softmax_probability(p_unk)
        # Oracle 5% FPR threshold on test known
        thr_ent_oracle = float(np.quantile(ent_raw, 0.95))
        thr_msp_oracle = float(np.quantile(1.0 - max_softmax_probability(p_test), 0.95))

        per_fam: dict[str, Any] = {}
        for fam in ("dos", "injection"):
            fmask = unk_family_labels == fam
            pf_preds = preds_unk[fmask]
            vals, cnts = np.unique(pf_preds, return_counts=True)
            n_f = int(fmask.sum())
            dist = {str(v): {"count": int(c), "pct": float(c / n_f * 100.0)} for v, c in zip(vals, cnts)}
            miss_as_benign = dist.get(benign_label, {}).get("pct", 0.0)
            per_fam[fam] = {
                "n": n_f,
                "predicted_class_distribution": dist,
                "miss_rate_predicted_benign_pct": float(miss_as_benign),
                "mean_entropy": float(ent_unk[fmask].mean()),
                "mean_one_minus_msp": float(msp_unk_ood[fmask].mean()),
                "flagged_unknown_recall_val5pct_entropy": float((ent_unk[fmask] > thr_ent).mean()),
                "flagged_unknown_recall_val5pct_1m_msp": float((msp_unk_ood[fmask] > thr_msp).mean()),
                "flagged_unknown_recall_oracle_test5pct_entropy": float((ent_unk[fmask] > thr_ent_oracle).mean()),
                "flagged_unknown_recall_oracle_test5pct_1m_msp": float((msp_unk_ood[fmask] > thr_msp_oracle).mean()),
            }

        msp_test_ood = 1.0 - max_softmax_probability(p_test)
        boot_unk = _group_bootstrap_unknown(test_groups, ent_raw, unk_groups, ent_unk, thr_ent)
        boot_unk_joint = _union_group_bootstrap_unknown(
            test_groups,
            ent_raw,
            msp_test_ood,
            thr_ent,
            thr_msp,
            unk_groups,
            ent_unk,
            msp_unk_ood,
            methodology="joint_union_host_pair_multinomial_bootstrap",
        )
        boot_unk_disjoint = _union_group_bootstrap_unknown(
            test_groups,
            ent_raw,
            msp_test_ood,
            thr_ent,
            thr_msp,
            unk_groups[unk_disjoint_mask],
            ent_unk[unk_disjoint_mask],
            msp_unk_ood[unk_disjoint_mask],
            methodology="strictly_disjoint_unknown_host_pair_bootstrap",
        )
        boot_unk_strat_joint = _stratified_group_bootstrap_unknown(
            test_groups,
            ent_raw,
            msp_test_ood,
            thr_ent,
            thr_msp,
            unk_groups,
            ent_unk,
            msp_unk_ood,
            methodology="three_stratum_joint_host_pair_multinomial_bootstrap",
        )
        boot_unk_strat_disjoint = _stratified_group_bootstrap_unknown(
            test_groups,
            ent_raw,
            msp_test_ood,
            thr_ent,
            thr_msp,
            unk_groups[unk_disjoint_mask],
            ent_unk[unk_disjoint_mask],
            msp_unk_ood[unk_disjoint_mask],
            methodology="two_sample_strictly_disjoint_host_pair_bootstrap",
        )
        s_disj = np.concatenate([ent_raw, ent_unk[unk_disjoint_mask]])
        y_disj = np.concatenate([np.zeros(len(ent_raw)), np.ones(int(unk_disjoint_mask.sum()))])
        has_ovlp = bool((~unk_disjoint_mask).any())
        if has_ovlp:
            s_ovlp = np.concatenate([ent_raw, ent_unk[~unk_disjoint_mask]])
            y_ovlp = np.concatenate([np.zeros(len(ent_raw)), np.ones(int((~unk_disjoint_mask).sum()))])
            ovlp_auroc = float(roc_auc_score(y_ovlp, s_ovlp))
            ovlp_auprc = float(average_precision_score(y_ovlp, s_ovlp))
        else:
            ovlp_auroc = None
            ovlp_auprc = None
        out["unknown_holdout_breakdown"].append({
            "model": model_name,
            "task": task,
            "seed": seed,
            "thresholds": {
                "val_5pct_fpr_entropy": thr_ent,
                "val_5pct_fpr_1m_msp": thr_msp,
                "oracle_test_5pct_fpr_entropy": thr_ent_oracle,
                "oracle_test_5pct_fpr_1m_msp": thr_msp_oracle,
            },
            "overall_oracle_recall_entropy": float((ent_unk > thr_ent_oracle).mean()),
            "overall_oracle_recall_1m_msp": float((msp_unk_ood > thr_msp_oracle).mean()),
            "host_pair_overlap_disjoint_eval": {
                "disjoint_n": int(unk_disjoint_mask.sum()),
                "disjoint_entropy_auroc": float(roc_auc_score(y_disj, s_disj)),
                "disjoint_entropy_auprc": float(average_precision_score(y_disj, s_disj)),
                "overlapping_n": int((~unk_disjoint_mask).sum()),
                "overlapping_entropy_auroc": ovlp_auroc,
                "overlapping_entropy_auprc": ovlp_auprc,
            },
            "per_family": per_fam,
            "group_bootstrap_95ci": boot_unk,
            "joint_union_bootstrap_95ci": boot_unk_joint,
            "disjoint_only_bootstrap_95ci": boot_unk_disjoint,
            "stratified_joint_bootstrap_95ci": boot_unk_strat_joint,
            "stratified_disjoint_bootstrap_95ci": boot_unk_strat_disjoint,
        })

        del p_val, p_test, p_test_cal, p_unk
        gc.collect()

    # ------------------------------------------------------------------
    # 5. Cross-dataset UNSW transfer audit (all 3 binary seed 42 models)
    # ------------------------------------------------------------------
    print("[UNSW] Loading NF-UNSW-NB15-v2...", flush=True)
    pipe = load_pipeline(config)
    df_unsw = pd.read_csv(unsw_cfg.raw_csv_path(), usecols=[*config.model_features, unsw_cfg.binary_label_col], low_memory=False)
    X_unsw_raw = df_unsw[config.model_features].to_numpy(dtype="float64")
    y_unsw = df_unsw[unsw_cfg.binary_label_col].to_numpy().astype(str)
    Xt_unsw = np.nan_to_num(pipe.transform(X_unsw_raw), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    del df_unsw, X_unsw_raw
    gc.collect()

    for model_name in ("random_forest", "lightgbm", "logreg"):
        for seed in seeds:
            print(f"[UNSW] Evaluating {model_name}/binary/seed{seed}...", flush=True)
            mp = config.path("processed_dir") / "models" / f"{config['dataset']['name']}_{model_name}_binary_seed{seed}.joblib"
            clf = joblib.load(mp)
            classes = [str(c) for c in clf.classes_]
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            y_unsw_idx = np.array([cls_to_idx[c] for c in y_unsw], dtype=np.int64)

            proba = clf.predict_proba(Xt_unsw).astype(np.float64)
            preds = clf.predict(Xt_unsw).astype(str)
            det = detection_metrics(y_unsw, preds, proba, classes, "binary")

            T = temperatures[(model_name, "binary", seed)]
            proba_cal = apply_temperature(proba, T)

            ent_u = predictive_entropy(proba)
            ent_u_cal = predictive_entropy(proba_cal)
            neg_msp_u = -max_softmax_probability(proba)
            is_err_u = (preds != y_unsw).astype(np.int64)
            correct_u = (preds == y_unsw).astype(np.float64)

            ece_u_raw, _ = expected_calibration_error(proba.max(axis=1), correct_u, 15)
            ece_u_cal, _ = expected_calibration_error(proba_cal.max(axis=1), correct_u, 15)

            thr_e = val_thresholds[(model_name, "binary", seed)]["entropy_5pct_val"]
            thr_m = val_thresholds[(model_name, "binary", seed)]["one_minus_msp_5pct_val"]
            def_e = ent_u > thr_e
            def_m = (1.0 - max_softmax_probability(proba)) > thr_m

            ton_ent = ton_raw_entropy_means[(model_name, "binary", seed)]
            out["cross_dataset_unsw"].append({
                "model": model_name,
                "task": "binary",
                "seed": seed,
                "n_target": int(len(y_unsw)),
                "detection": det,
                "entropy_raw": _stats(ent_u),
                "entropy_calibrated": _stats(ent_u_cal),
                "ton_test_mean_entropy": ton_ent,
                "entropy_surge_ratio_vs_ton_test": float(ent_u.mean() / ton_ent) if ton_ent else None,
                "error_detection": {
                    "error_rate": float(is_err_u.mean()),
                    "entropy_auroc": float(roc_auc_score(is_err_u, ent_u)),
                    "entropy_auprc": float(average_precision_score(is_err_u, ent_u)),
                    "neg_msp_auroc": float(roc_auc_score(is_err_u, neg_msp_u)),
                    "neg_msp_auprc": float(average_precision_score(is_err_u, neg_msp_u)),
                },
                "calibration_under_shift": {
                    "source_temperature": T,
                    "ece_uncal": float(ece_u_raw),
                    "ece_cal": float(ece_u_cal),
                    "nll_uncal": nll(proba, y_unsw_idx),
                    "nll_cal": nll(proba_cal, y_unsw_idx),
                    "brier_uncal": brier_score(proba, y_unsw_idx, len(classes)),
                    "brier_cal": brier_score(proba_cal, y_unsw_idx, len(classes)),
                },
                "deferral_at_val_5pct_fpr": {
                    "defer_rate_entropy": float(def_e.mean()),
                    "accepted_error_rate_entropy": float(is_err_u[~def_e].mean()) if (~def_e).any() else None,
                    "deferred_error_rate_entropy": float(is_err_u[def_e].mean()) if def_e.any() else None,
                    "defer_rate_1m_msp": float(def_m.mean()),
                    "accepted_error_rate_1m_msp": float(is_err_u[~def_m].mean()) if (~def_m).any() else None,
                    "deferred_error_rate_1m_msp": float(is_err_u[def_m].mean()) if def_m.any() else None,
                },
            })
            del clf, proba, proba_cal
            gc.collect()

    del Xt_unsw
    gc.collect()

    # ------------------------------------------------------------------
    # 6. End-to-end Windows efficiency timing (batch = 50,000, n_repeat = 5 + 1 warmup)
    # ------------------------------------------------------------------
    print("[Efficiency] Measuring end-to-end latency & process RSS on Windows...")
    proc = psutil.Process(os.getpid())

    def _time_fn(fn, n_rep: int = 5):
        fn()  # warmup
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        arr = np.array(ts)
        return float(arr.mean()), float(arr.std())

    def _preprocess_fn():
        xt = pipe.transform(raw_batch)
        return np.nan_to_num(xt, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")

    prep_mean, prep_std = _time_fn(_preprocess_fn, 5)
    Xt_batch = _preprocess_fn()
    n_b = len(raw_batch)

    prim_seed = config.primary_seed
    eff_models = []
    for model_name in ("logreg", "random_forest", "lightgbm"):
        for task in ("binary", "multiclass"):
            mp = config.path("processed_dir") / "models" / f"{config['dataset']['name']}_{model_name}_{task}_seed{prim_seed}.joblib"
            gc.collect()
            rss_before = proc.memory_info().rss
            clf = joblib.load(mp)
            rss_loaded = proc.memory_info().rss

            pp_mean, pp_std = _time_fn(lambda: clf.predict_proba(Xt_batch), 5)

            T = temperatures[(model_name, task, prim_seed)]
            def _e2e():
                xt = _preprocess_fn()
                p = clf.predict_proba(xt)
                p_c = apply_temperature(p, T)
                _ = predictive_entropy(p_c)
                _ = max_softmax_probability(p_c)

            e2e_mean, e2e_std = _time_fn(_e2e, 5)
            rss_after = proc.memory_info().rss

            eff_models.append({
                "model": model_name,
                "task": task,
                "seed": prim_seed,
                "model_size_bytes": int(mp.stat().st_size),
                "predict_proba_only": {
                    "batch_mean_s": pp_mean,
                    "batch_std_s": pp_std,
                    "us_per_record": float(1e6 * pp_mean / n_b),
                    "throughput_rec_per_s": float(n_b / pp_mean),
                },
                "end_to_end_full_trust": {
                    "batch_mean_s": e2e_mean,
                    "batch_std_s": e2e_std,
                    "us_per_record": float(1e6 * e2e_mean / n_b),
                    "throughput_rec_per_s": float(n_b / e2e_mean),
                },
                "rss_mb_loaded_delta": float((rss_loaded - rss_before) / (1024**2)),
                "rss_mb_total_process": float(rss_after / (1024**2)),
            })
            del clf
            gc.collect()

    out["efficiency_windows"] = {
        "batch_size": n_b,
        "n_repeat": 5,
        "seed": prim_seed,
        "preprocess_only": {
            "batch_mean_s": prep_mean,
            "batch_std_s": prep_std,
            "us_per_record": float(1e6 * prep_mean / n_b),
            "throughput_rec_per_s": float(n_b / prep_mean),
        },
        "models": eff_models,
    }

    # Aggregate 3-seed mean +/- std across all completed runs
    def _agg(vals: list[float | None]) -> dict[str, Any]:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        if not clean:
            return {"n": 0, "mean": None, "std": None, "values": []}
        arr = np.asarray(clean, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "values": [float(x) for x in clean],
        }

    ms_summary: dict[str, Any] = {"in_distribution_test": {}, "unknown_holdout": {}, "cross_dataset_unsw": {}}
    for mt in sorted({(r["model"], r["task"]) for r in out["in_distribution_test"]}):
        m, t = mt
        key = f"{m}/{t}"
        rows_id = [r for r in out["in_distribution_test"] if r["model"] == m and r["task"] == t]
        ms_summary["in_distribution_test"][key] = {
            "seeds": [r["seed"] for r in rows_id],
            "macro_f1": _agg([det_lookup[(m, t, r["seed"])]["metrics"]["macro_f1"] for r in rows_id]),
            "mcc": _agg([det_lookup[(m, t, r["seed"])]["metrics"]["mcc"] for r in rows_id]),
            "error_rate": _agg([r["error_detection"]["error_rate"] for r in rows_id]),
            "ece_uncal": _agg([r["calibration"]["ece_uncal"] for r in rows_id]),
            "ece_cal": _agg([r["calibration"]["ece_cal"] for r in rows_id]),
            "temperature": _agg([r["calibration"]["temperature"] for r in rows_id]),
            "error_entropy_auroc": _agg([r["error_detection"]["entropy_auroc"] for r in rows_id]),
            "error_1m_msp_auroc": _agg([r["error_detection"]["neg_msp_auroc"] for r in rows_id]),
            "tie_safe_test_coverage": _agg([r["selective_extras"]["validation_calibrated_1pct_risk_tie_safe"]["tie_safe_test_coverage"] for r in rows_id]),
            "tie_safe_test_risk": _agg([r["selective_extras"]["validation_calibrated_1pct_risk_tie_safe"]["tie_safe_test_risk"] for r in rows_id]),
        }
        rows_uk = [r for r in out["unknown_holdout_breakdown"] if r["model"] == m and r["task"] == t]
        ms_summary["unknown_holdout"][key] = {
            "seeds": [r["seed"] for r in rows_uk],
            "unknown_auroc_entropy": _agg([r["stratified_joint_bootstrap_95ci"]["unknown_auroc_entropy"]["boot_mean"] for r in rows_uk]),
            "unknown_auroc_1m_msp": _agg([r["stratified_joint_bootstrap_95ci"]["unknown_auroc_1m_msp"]["boot_mean"] for r in rows_uk]),
            "disjoint_entropy_auroc": _agg([r["host_pair_overlap_disjoint_eval"]["disjoint_entropy_auroc"] for r in rows_uk]),
            "recall_val5pct_entropy": _agg([r["stratified_joint_bootstrap_95ci"]["unknown_recall_at_val_5pct_fpr_entropy"]["boot_mean"] for r in rows_uk]),
            "recall_val5pct_1m_msp": _agg([r["stratified_joint_bootstrap_95ci"]["unknown_recall_at_val_5pct_fpr_1m_msp"]["boot_mean"] for r in rows_uk]),
            "dos_miss_benign_pct": _agg([r["per_family"]["dos"]["miss_rate_predicted_benign_pct"] for r in rows_uk]),
            "injection_miss_benign_pct": _agg([r["per_family"]["injection"]["miss_rate_predicted_benign_pct"] for r in rows_uk]),
        }

    for m in ("random_forest", "lightgbm", "logreg"):
        rows_u = [r for r in out["cross_dataset_unsw"] if r["model"] == m]
        if rows_u:
            ms_summary["cross_dataset_unsw"][f"{m}/binary"] = {
                "seeds": [r["seed"] for r in rows_u],
                "mcc": _agg([r["detection"]["mcc"] for r in rows_u]),
                "error_det_auroc_entropy": _agg([r["error_detection"]["entropy_auroc"] for r in rows_u]),
                "defer_rate_entropy": _agg([r["deferral_at_val_5pct_fpr"]["defer_rate_entropy"] for r in rows_u]),
                "entropy_surge_ratio": _agg([r["entropy_surge_ratio_vs_ton_test"] for r in rows_u]),
            }
    out["multi_seed_summary"] = ms_summary

    write_json(out, OUT_PATH)
    print(f"[DONE] Saved complete audit to {OUT_PATH} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
