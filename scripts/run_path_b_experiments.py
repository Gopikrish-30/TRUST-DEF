"""Path B Core Method Experiments: QP-ZOP + CE-CRC + SW-CE-CRC across 2 Full Datasets.

Runs on:
  1. NF-ToN-IoT-v2 (16,940,496 flows; 10 classes; holdout={dos, injection}):
     * QP-ZOP vs. Approach A split comparison (per-class support, pair feasibility, PSI!)
     * 3-seed (42, 13, 2024) training of RF (bin/multi), LGBM (bin), sqrt-LGBM (multi) on QP-ZOP
     * Full per-class Precision/Recall/F1 across ALL 8 known classes (fixing 0-support!)
     * Exact 500-trial host-pair exchangeability verification: Flow-CRC vs. CE-CRC
       across alpha in {0.005, 0.01, 0.02, 0.05}
     * Shift-weighted SW-CE-CRC vs. CE-CRC vs. Flow-CRC on cal->test, cal->val, cal->UNSW
  2. NF-UNSW-NB15-v2 (2,390,275 flows; 10 classes):
     * Bipartite zero-overlap holdout feasibility audit (all 9 attack families)
     * 3-seed QP-ZOP in-domain evaluation (RF bin/multi, LGBM bin, sqrt-LGBM multi)
     * Exact 500-trial host-pair exchangeability verification: Flow-CRC vs. CE-CRC

Saves incrementally to `outputs/metrics/path_b_results.json`.
"""
from __future__ import annotations

import gc
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score

from trust_def.ce_crc import (
    estimate_pair_shift_weights,
    evaluate_pair_risk,
    fit_ce_crc,
    verify_exchangeability_trials,
)
from trust_def.config_loader import Config
from trust_def.conformal import conformal_risk_control_threshold
from trust_def.drift import psi as compute_psi
from trust_def.preprocessing import fit_transform_train, transform
from trust_def.qp_split import PART_NAMES, qp_zop_split
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.path_b")


def _sqrt_weights(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.maximum(np.bincount(y_idx, minlength=n_classes).astype(np.float64), 1.0)
    w = np.sqrt(counts.sum() / (n_classes * counts))
    w = w / w.mean()
    return w[y_idx].astype(np.float32)


def _mean_psi(X_ref: np.ndarray, X_tgt: np.ndarray, max_ref: int = 200_000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    ir = rng.choice(len(X_ref), size=min(len(X_ref), max_ref), replace=False)
    it = rng.choice(len(X_tgt), size=min(len(X_tgt), max_ref), replace=False)
    Xr, Xt = X_ref[ir], X_tgt[it]
    vals = []
    for j in range(Xr.shape[1]):
        edges = np.unique(np.quantile(Xr[:, j], np.linspace(0, 1, 11)))
        if len(edges) < 3:
            continue
        p = np.histogram(Xr[:, j], bins=edges)[0].astype(np.float64)
        q = np.histogram(Xt[:, j], bins=edges)[0].astype(np.float64)
        p = np.clip(p / max(p.sum(), 1.0), 1e-6, 1.0)
        q = np.clip(q / max(q.sum(), 1.0), 1e-6, 1.0)
        vals.append(float(np.sum((q - p) * np.log(q / p))))
    return float(np.mean(vals)) if vals else 0.0


def _load_dataset_with_pairs(
    csv_path: str, feats: list[str], lbl_col: str, bin_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    src_ip, dst_ip = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
    usecols = list({*feats, lbl_col, bin_col, src_ip, dst_ip})
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)
    # Count rows first for compact preallocation? Faster: chunk list for UNSW, 2-pass for ToN.
    xs, yms, ybs, ps = [], [], [], []
    for ch in pd.read_csv(csv_path, usecols=usecols, chunksize=1_000_000):
        vals = np.clip(ch[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        xs.append(vals)
        yms.append(ch[lbl_col].astype(str).to_numpy(dtype=object))
        ybs.append(ch[bin_col].to_numpy(dtype=np.int8))
        ps.append((ch[src_ip].astype(str) + "|" + ch[dst_ip].astype(str)).to_numpy(dtype=object))
    return np.vstack(xs), np.concatenate(yms), np.concatenate(ybs), np.concatenate(ps)


def _load_ton_qp_split(
    cfg: Config, holdout: list[str], seed: int = 42
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    csv_path = str(cfg._repo_root() / "data" / "raw" / "NF-ToN-IoT-v2.csv")
    feats = cfg.model_features
    lbl_col = cfg.multiclass_label_col
    bin_col = cfg.binary_label_col
    src_ip, dst_ip = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"

    # Pass 1: pairs + labels only (low RAM).
    p_chunks, y_chunks = [], []
    for ch in pd.read_csv(csv_path, usecols=[src_ip, dst_ip, lbl_col], chunksize=1_000_000):
        p_chunks.append((ch[src_ip].astype(str) + "|" + ch[dst_ip].astype(str)).to_numpy(dtype=object))
        y_chunks.append(ch[lbl_col].astype(str).to_numpy(dtype=object))
    pairs = np.concatenate(p_chunks)
    y_all = np.concatenate(y_chunks)
    del p_chunks, y_chunks
    gc.collect()

    qp = qp_zop_split(pairs, y_all, holdout_classes=holdout, seed=seed)
    assign = qp.partition
    del y_all
    gc.collect()

    parts = PART_NAMES[:5]
    counts = {pi: int((assign == pi).sum()) for pi in range(5)}
    n_f = len(feats)
    Xs = {parts[pi]: np.empty((counts[pi], n_f), dtype=np.float32) for pi in range(5)}
    ym = {parts[pi]: np.empty(counts[pi], dtype=object) for pi in range(5)}
    yb = {parts[pi]: np.empty(counts[pi], dtype=np.int8) for pi in range(5)}
    pr = {parts[pi]: np.empty(counts[pi], dtype=object) for pi in range(5)}
    ptrs = {pi: 0 for pi in range(5)}
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)

    row_off = 0
    usecols = list({*feats, lbl_col, bin_col})
    for ch in pd.read_csv(csv_path, usecols=usecols, chunksize=1_000_000):
        m = len(ch)
        a_sl = assign[row_off : row_off + m]
        vals = np.clip(ch[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        lbls = ch[lbl_col].astype(str).to_numpy(dtype=object)
        blbls = ch[bin_col].to_numpy(dtype=np.int8)
        psl = pairs[row_off : row_off + m]
        for pi in range(5):
            mask = a_sl == pi
            cm = int(mask.sum())
            if cm > 0:
                s0 = ptrs[pi]
                Xs[parts[pi]][s0 : s0 + cm] = vals[mask]
                ym[parts[pi]][s0 : s0 + cm] = lbls[mask]
                yb[parts[pi]][s0 : s0 + cm] = blbls[mask]
                pr[parts[pi]][s0 : s0 + cm] = psl[mask]
                ptrs[pi] = s0 + cm
        row_off += m

    del pairs, assign
    gc.collect()
    return Xs, ym, yb, pr, qp.stats


def _per_class_report(classes: list[str], y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(classes))), zero_division=0)
    return {
        c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])}
        for i, c in enumerate(classes)
    }


def main() -> int:
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    feats = cfg.model_features
    out_path = cfg.path("metrics_dir") / "path_b_results.json"
    t0 = time.time()
    results: dict[str, Any] = {"seeds": [42, 13, 2024], "alphas": [0.005, 0.01, 0.02, 0.05]}

    def _flush() -> None:
        results["elapsed_sec"] = float(time.time() - t0)
        write_json(results, out_path)

    # ------------------------------------------------------------------
    # PART 1: NF-ToN-IoT-v2 with QP-ZOP (0/256 overlap, rare-class coverage!)
    # ------------------------------------------------------------------
    LOG.info("[1/3] Building QP-ZOP split on NF-ToN-IoT-v2 (16.94M flows) ...")
    X_ton_raw, ym_ton, yb_ton, pr_ton, ton_qp_stats = _load_ton_qp_split(cfg, ["dos", "injection"], seed=42)
    pipe_ton, X_tr = fit_transform_train(cfg, X_ton_raw["train"])
    Xt_ton = {"train": X_tr}
    for sp in ("calibration", "validation", "test", "unknown_holdout"):
        Xt_ton[sp] = transform(cfg, pipe_ton, X_ton_raw[sp])
    del X_ton_raw
    gc.collect()

    psi_val = _mean_psi(Xt_ton["train"], Xt_ton["validation"])
    psi_te = _mean_psi(Xt_ton["train"], Xt_ton["test"])
    psi_cal_te = _mean_psi(Xt_ton["calibration"], Xt_ton["test"])
    psi_cal_val = _mean_psi(Xt_ton["calibration"], Xt_ton["validation"])
    ton_qp_stats["mean_psi_vs_train"] = {"validation": psi_val, "test": psi_te}
    ton_qp_stats["mean_psi_vs_cal"] = {"validation": psi_cal_val, "test": psi_cal_te}
    LOG.info("  QP-ZOP PSI vs train: val=%.4f (old Appr.A 0.3065) | test=%.4f (old 0.0864)", psi_val, psi_te)
    for c in ("ransomware", "backdoor", "xss", "mitm", "ddos", "password", "scanning", "Benign"):
        sup = ton_qp_stats["per_class_support"][c]
        LOG.info("    %-12s: tr=%7d cal=%7d val=%7d test=%7d | pairs_te=%d",
                 c, sup["train"], sup["calibration"], sup["validation"], sup["test"], sup["pair_counts"]["test"])

    # Load UNSW raw for cross-network SW-CE-CRC shift evaluation!
    X_unsw_raw, ym_unsw_all, yb_unsw_all, pr_unsw_all = _load_dataset_with_pairs(
        str(cfg._repo_root() / "data" / "raw" / "NF-UNSW-NB15-v2.csv"),
        feats, cfg.multiclass_label_col, cfg.binary_label_col,
    )
    X_unsw_tonstd = transform(cfg, pipe_ton, X_unsw_raw)

    mc_classes = sorted(np.unique(ym_ton["train"].astype(str)).tolist())
    c2i = {c: i for i, c in enumerate(mc_classes)}
    ym_i = {sp: np.array([c2i[str(c)] for c in ym_ton[sp]], dtype=np.int64) for sp in ("train", "calibration", "validation", "test")}
    yb_i = {sp: yb_ton[sp].astype(np.int64) for sp in ("train", "calibration", "validation", "test")}

    ton_runs: dict[str, list[dict[str, Any]]] = {}
    ton_trials: dict[str, dict[str, Any]] = {}
    ton_shift_crc: dict[str, Any] = {}

    # Estimate label-free shift weights ONCE from cal vs test / val / UNSW.
    LOG.info("  Estimating label-free host-pair shift weights (cal->test, cal->val, cal->UNSW) ...")
    w_cal_te = estimate_pair_shift_weights(Xt_ton["calibration"], pr_ton["calibration"], Xt_ton["test"], pr_ton["test"])
    w_cal_va = estimate_pair_shift_weights(Xt_ton["calibration"], pr_ton["calibration"], Xt_ton["validation"], pr_ton["validation"])
    w_cal_un = estimate_pair_shift_weights(Xt_ton["calibration"], pr_ton["calibration"], X_unsw_tonstd, pr_unsw_all)

    for mname, task in [("rf", "multiclass"), ("lgbm_sqrt", "multiclass"), ("rf", "binary"), ("lgbm", "binary")]:
        key = f"{mname}/{task}"
        ton_runs[key] = []
        ytr = ym_i["train"] if task == "multiclass" else yb_i["train"]
        yca = ym_i["calibration"] if task == "multiclass" else yb_i["calibration"]
        yva = ym_i["validation"] if task == "multiclass" else yb_i["validation"]
        yte = ym_i["test"] if task == "multiclass" else yb_i["test"]
        cls_l = mc_classes if task == "multiclass" else ["0", "1"]

        for seed in (42, 13, 2024):
            set_global_seed(seed)
            if mname == "rf":
                clf = RandomForestClassifier(n_estimators=100, max_depth=18, max_samples=0.1, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
                clf.fit(Xt_ton["train"], ytr)
            elif mname == "lgbm_sqrt":
                clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, n_jobs=-1, random_state=seed, verbose=-1)
                clf.fit(Xt_ton["train"], ytr, sample_weight=_sqrt_weights(ytr, len(cls_l)))
            else:
                clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
                clf.fit(Xt_ton["train"], ytr)

            p_ca = clf.predict_proba(Xt_ton["calibration"]).astype(np.float32)
            p_va = clf.predict_proba(Xt_ton["validation"]).astype(np.float32)
            p_te = clf.predict_proba(Xt_ton["test"]).astype(np.float32)
            p_un = clf.predict_proba(Xt_ton["unknown_holdout"]).astype(np.float32)

            pr_ca, pr_va, pr_te = p_ca.argmax(1), p_va.argmax(1), p_te.argmax(1)
            c_ca = (pr_ca == yca).astype(np.float64)
            c_va = (pr_va == yva).astype(np.float64)
            c_te = (pr_te == yte).astype(np.float64)
            m_ca, m_va, m_te = max_softmax_probability(p_ca), max_softmax_probability(p_va), max_softmax_probability(p_te)
            e_te, e_un = predictive_entropy(p_te), predictive_entropy(p_un)

            # Flow-CRC vs CE-CRC vs SW-CE-CRC at alpha=0.01
            fc = conformal_risk_control_threshold(m_ca, c_ca, alpha=0.01)
            ce = fit_ce_crc(m_ca, c_ca, pr_ton["calibration"], alpha=0.01)
            sw_te = fit_ce_crc(m_ca, c_ca, pr_ton["calibration"], alpha=0.01, pair_weights=w_cal_te)

            rec: dict[str, Any] = {
                "seed": seed,
                "mcc": float(matthews_corrcoef(yte, pr_te)),
                "macro_f1": float(f1_score(yte, pr_te, average="macro", zero_division=0)),
                "balanced_acc": float(balanced_accuracy_score(yte, pr_te)),
                "weighted_f1": float(f1_score(yte, pr_te, average="weighted", zero_division=0)),
                "err_auroc_ent": float(roc_auc_score((1 - c_te).astype(int), e_te)),
                "err_auroc_1m_msp": float(roc_auc_score((1 - c_te).astype(int), 1.0 - m_te)),
                "ood_ent_auroc": float(roc_auc_score(np.concatenate([np.zeros(len(e_te)), np.ones(len(e_un))]), np.concatenate([e_te, e_un]))),
                "flow_crc_test": evaluate_pair_risk(m_te, c_te, pr_ton["test"], fc["lambda_hat"]),
                "ce_crc_test": evaluate_pair_risk(m_te, c_te, pr_ton["test"], ce["lambda_hat"]),
                "sw_ce_crc_test": evaluate_pair_risk(m_te, c_te, pr_ton["test"], sw_te["lambda_hat"]),
            }
            if task == "multiclass" and seed == 42:
                rec["per_class_s42"] = _per_class_report(cls_l, yte, pr_te)
            ton_runs[key].append(rec)

            # On seed 42, run 500 random host-pair exchangeability trials across alphas!
            if seed == 42:
                s_comb = np.concatenate([m_ca, m_te])
                c_comb = np.concatenate([c_ca, c_te])
                p_comb = np.concatenate([pr_ton["calibration"], pr_ton["test"]])
                ton_trials[key] = {
                    str(a): verify_exchangeability_trials(s_comb, c_comb, p_comb, alpha=a, n_trials=500, seed=42)
                    for a in (0.005, 0.01, 0.02, 0.05)
                }
                if task == "binary":
                    p_uw = clf.predict_proba(X_unsw_tonstd).astype(np.float32)
                    c_uw = (p_uw.argmax(1) == yb_unsw_all).astype(np.float64)
                    m_uw = max_softmax_probability(p_uw)
                    sw_va = fit_ce_crc(m_ca, c_ca, pr_ton["calibration"], alpha=0.01, pair_weights=w_cal_va)
                    sw_uw = fit_ce_crc(m_ca, c_ca, pr_ton["calibration"], alpha=0.01, pair_weights=w_cal_un)
                    ton_shift_crc[key] = {
                        "val_shift": {
                            "flow_crc": evaluate_pair_risk(m_va, c_va, pr_ton["validation"], fc["lambda_hat"]),
                            "ce_crc": evaluate_pair_risk(m_va, c_va, pr_ton["validation"], ce["lambda_hat"]),
                            "sw_ce_crc": evaluate_pair_risk(m_va, c_va, pr_ton["validation"], sw_va["lambda_hat"]),
                        },
                        "unsw_shift": {
                            "flow_crc": evaluate_pair_risk(m_uw, c_uw, pr_unsw_all, fc["lambda_hat"]),
                            "ce_crc": evaluate_pair_risk(m_uw, c_uw, pr_unsw_all, ce["lambda_hat"]),
                            "sw_ce_crc": evaluate_pair_risk(m_uw, c_uw, pr_unsw_all, sw_uw["lambda_hat"]),
                        },
                    }
            LOG.info("  ToN QP-ZOP %s s%d: MCC=%.4f MacroF1=%.4f OOD=%.4f | FlowCRC pair_r=%.4f cov=%.3f | CE-CRC pair_r=%.4f cov=%.3f",
                     key, seed, rec["mcc"], rec["macro_f1"], rec["ood_ent_auroc"],
                     rec["flow_crc_test"]["pair_uncond_risk_mean"], rec["flow_crc_test"]["flow_coverage"],
                     rec["ce_crc_test"]["pair_uncond_risk_mean"], rec["ce_crc_test"]["flow_coverage"])

        results["ton_qp_zop"] = {
            "split_stats": ton_qp_stats,
            "runs": ton_runs,
            "exchangeability_500trials": ton_trials,
            "shift_crc": ton_shift_crc,
        }
        _flush()

    del Xt_ton, X_unsw_tonstd
    gc.collect()

    # ------------------------------------------------------------------
    # PART 2: NF-UNSW-NB15-v2 (2.39M flows, 10 classes) — Second Full Benchmark!
    # ------------------------------------------------------------------
    LOG.info("[2/3] Auditing NF-UNSW-NB15-v2 zero-overlap holdout feasibility ...")
    unsw_feas: dict[str, Any] = {}
    attack_fams = sorted([c for c in np.unique(ym_unsw_all).tolist() if c != "Benign"])
    for fam in attack_fams:
        is_f = ym_unsw_all == fam
        f_pairs = set(np.unique(pr_unsw_all[is_f]).tolist())
        excl = (~is_f) & np.fromiter((p in f_pairs for p in pr_unsw_all), dtype=bool, count=len(pr_unsw_all))
        rem_atk = int(((~is_f) & (~excl) & (ym_unsw_all != "Benign")).sum())
        unsw_feas[fam] = {
            "holdout_rows": int(is_f.sum()),
            "holdout_pairs": int(len(f_pairs)),
            "excluded_known_rows": int(excl.sum()),
            "excluded_pct_known": float(excl.sum() / max((~is_f).sum(), 1)),
            "remaining_other_attack_rows": rem_atk,
        }
    LOG.info("  UNSW bipartite check complete (e.g. DoS leaves %d other-attack rows)", unsw_feas["DoS"]["remaining_other_attack_rows"])

    LOG.info("[3/3] Running QP-ZOP + 3-seed + 500-trial CE-CRC on NF-UNSW-NB15-v2 (in-domain 10-class & binary) ...")
    qp_u = qp_zop_split(pr_unsw_all, ym_unsw_all, holdout_classes=[], seed=42)
    au = qp_u.partition
    pipe_u, Xu_tr = fit_transform_train(cfg, X_unsw_raw[au == 0])
    Xu = {
        "train": Xu_tr,
        "calibration": transform(cfg, pipe_u, X_unsw_raw[au == 1]),
        "validation": transform(cfg, pipe_u, X_unsw_raw[au == 2]),
        "test": transform(cfg, pipe_u, X_unsw_raw[au == 3]),
    }
    yu_mc = {sp: ym_unsw_all[au == pi] for pi, sp in enumerate(PART_NAMES[:4])}
    yu_bn = {sp: yb_unsw_all[au == pi] for pi, sp in enumerate(PART_NAMES[:4])}
    pu_sp = {sp: pr_unsw_all[au == pi] for pi, sp in enumerate(PART_NAMES[:4])}
    del X_unsw_raw
    gc.collect()

    u_cls = sorted(np.unique(yu_mc["train"]).tolist())
    uc2i = {c: i for i, c in enumerate(u_cls)}
    yu_mi = {sp: np.array([uc2i[str(c)] for c in yu_mc[sp]], dtype=np.int64) for sp in PART_NAMES[:4]}
    yu_bi = {sp: yu_bn[sp].astype(np.int64) for sp in PART_NAMES[:4]}

    unsw_runs: dict[str, list[dict[str, Any]]] = {}
    unsw_trials: dict[str, dict[str, Any]] = {}
    for mname, task in [("rf", "multiclass"), ("lgbm_sqrt", "multiclass"), ("rf", "binary"), ("lgbm", "binary")]:
        key = f"{mname}/{task}"
        unsw_runs[key] = []
        ytr = yu_mi["train"] if task == "multiclass" else yu_bi["train"]
        yca = yu_mi["calibration"] if task == "multiclass" else yu_bi["calibration"]
        yte = yu_mi["test"] if task == "multiclass" else yu_bi["test"]
        cls_l = u_cls if task == "multiclass" else ["0", "1"]

        for seed in (42, 13, 2024):
            set_global_seed(seed)
            if mname == "rf":
                clf = RandomForestClassifier(n_estimators=100, max_depth=18, max_samples=0.2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
                clf.fit(Xu["train"], ytr)
            elif mname == "lgbm_sqrt":
                clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, n_jobs=-1, random_state=seed, verbose=-1)
                clf.fit(Xu["train"], ytr, sample_weight=_sqrt_weights(ytr, len(cls_l)))
            else:
                clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
                clf.fit(Xu["train"], ytr)

            p_ca = clf.predict_proba(Xu["calibration"]).astype(np.float32)
            p_te = clf.predict_proba(Xu["test"]).astype(np.float32)
            c_ca = (p_ca.argmax(1) == yca).astype(np.float64)
            c_te = (p_te.argmax(1) == yte).astype(np.float64)
            m_ca, m_te = max_softmax_probability(p_ca), max_softmax_probability(p_te)
            fc = conformal_risk_control_threshold(m_ca, c_ca, alpha=0.01)
            ce = fit_ce_crc(m_ca, c_ca, pu_sp["calibration"], alpha=0.01)
            rec = {
                "seed": seed,
                "mcc": float(matthews_corrcoef(yte, p_te.argmax(1))),
                "macro_f1": float(f1_score(yte, p_te.argmax(1), average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(yte, p_te.argmax(1), average="weighted", zero_division=0)),
                "flow_crc_test": evaluate_pair_risk(m_te, c_te, pu_sp["test"], fc["lambda_hat"]),
                "ce_crc_test": evaluate_pair_risk(m_te, c_te, pu_sp["test"], ce["lambda_hat"]),
            }
            if task == "multiclass" and seed == 42:
                rec["per_class_s42"] = _per_class_report(cls_l, yte, p_te.argmax(1))
            unsw_runs[key].append(rec)
            if seed == 42:
                unsw_trials[key] = {
                    str(a): verify_exchangeability_trials(
                        np.concatenate([m_ca, m_te]),
                        np.concatenate([c_ca, c_te]),
                        np.concatenate([pu_sp["calibration"], pu_sp["test"]]),
                        alpha=a, n_trials=500, seed=42,
                    )
                    for a in (0.005, 0.01, 0.02, 0.05)
                }
            LOG.info("  UNSW QP-ZOP %s s%d: MCC=%.4f MacroF1=%.4f | FlowCRC pair_r=%.4f | CE-CRC pair_r=%.4f",
                     key, seed, rec["mcc"], rec["macro_f1"],
                     rec["flow_crc_test"]["pair_uncond_risk_mean"],
                     rec["ce_crc_test"]["pair_uncond_risk_mean"])

    results["unsw_qp_zop"] = {
        "holdout_feasibility_audit": unsw_feas,
        "split_stats": qp_u.stats,
        "runs": unsw_runs,
        "exchangeability_500trials": unsw_trials,
    }
    _flush()
    LOG.info("Path B experiments complete in %.1f min -> %s", (time.time() - t0) / 60.0, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
