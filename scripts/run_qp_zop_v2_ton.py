"""Quick QP-ZOP v2 verification on NF-ToN-IoT-v2 (balanced pair counts + train-first rare quotas).

Re-evaluates ToN QP-ZOP v2 (seed 42 for speed, ~12 min) comparing directly against
Approach A and QP-ZOP v1, saving `outputs/metrics/path_b_ton_qpv2.json`.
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

from trust_def.ce_crc import evaluate_pair_risk, fit_ce_crc, verify_exchangeability_trials
from trust_def.config_loader import Config
from trust_def.conformal import conformal_risk_control_threshold
from trust_def.preprocessing import fit_transform_train, transform
from trust_def.qp_split import PART_NAMES, qp_zop_split
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.qp_v2")


def _sqrt_weights(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.maximum(np.bincount(y_idx, minlength=n_classes).astype(np.float64), 1.0)
    w = np.sqrt(counts.sum() / (n_classes * counts))
    w = w / w.mean()
    return w[y_idx].astype(np.float32)


def _mean_psi(X_ref: np.ndarray, X_tgt: np.ndarray, max_ref: int = 200_000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    Xr = X_ref[rng.choice(len(X_ref), size=min(len(X_ref), max_ref), replace=False)]
    Xt = X_tgt[rng.choice(len(X_tgt), size=min(len(X_tgt), max_ref), replace=False)]
    vals = []
    for j in range(Xr.shape[1]):
        edges = np.unique(np.quantile(Xr[:, j], np.linspace(0, 1, 11)))
        if len(edges) < 3:
            continue
        p = np.clip(np.histogram(Xr[:, j], bins=edges)[0].astype(np.float64), 1e-6, None)
        q = np.clip(np.histogram(Xt[:, j], bins=edges)[0].astype(np.float64), 1e-6, None)
        p /= p.sum()
        q /= q.sum()
        vals.append(float(np.sum((q - p) * np.log(q / p))))
    return float(np.mean(vals))


def main() -> int:
    set_global_seed(42)
    t0 = time.time()
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    csv_path = str(cfg._repo_root() / "data" / "raw" / "NF-ToN-IoT-v2.csv")
    feats = cfg.model_features
    lbl_col, bin_col = cfg.multiclass_label_col, cfg.binary_label_col
    src_ip, dst_ip = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"

    p_chunks, y_chunks = [], []
    for ch in pd.read_csv(csv_path, usecols=[src_ip, dst_ip, lbl_col], chunksize=1_000_000):
        p_chunks.append((ch[src_ip].astype(str) + "|" + ch[dst_ip].astype(str)).to_numpy(dtype=object))
        y_chunks.append(ch[lbl_col].astype(str).to_numpy(dtype=object))
    pairs = np.concatenate(p_chunks)
    y_all = np.concatenate(y_chunks)
    del p_chunks, y_chunks
    gc.collect()

    qp = qp_zop_split(pairs, y_all, holdout_classes=["dos", "injection"], pair_balance_weight=2.0, seed=42)
    assign = qp.partition
    del y_all
    gc.collect()
    LOG.info("QP-ZOP v2 pairs: %s", qp.stats["partition_pairs"])
    LOG.info("QP-ZOP v2 rows : %s", qp.stats["partition_rows"])
    for c in ("ransomware", "backdoor", "xss", "mitm", "ddos", "password", "scanning", "Benign"):
        sup = qp.stats["per_class_support"][c]
        LOG.info("  %-12s: tr=%7d cal=%7d val=%7d test=%7d", c, sup["train"], sup["calibration"], sup["validation"], sup["test"])

    parts = PART_NAMES[:5]
    counts = {pi: int((assign == pi).sum()) for pi in range(5)}
    Xs = {parts[pi]: np.empty((counts[pi], len(feats)), dtype=np.float32) for pi in range(5)}
    ym = {parts[pi]: np.empty(counts[pi], dtype=object) for pi in range(5)}
    yb = {parts[pi]: np.empty(counts[pi], dtype=np.int8) for pi in range(5)}
    pr = {parts[pi]: np.empty(counts[pi], dtype=object) for pi in range(5)}
    ptrs = {pi: 0 for pi in range(5)}
    f32_min, f32_max = np.float64(np.finfo(np.float32).min), np.float64(np.finfo(np.float32).max)

    row_off = 0
    for ch in pd.read_csv(csv_path, usecols=list({*feats, lbl_col, bin_col}), chunksize=1_000_000):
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

    pipe, X_tr = fit_transform_train(cfg, Xs["train"])
    Xt = {"train": X_tr, **{sp: transform(cfg, pipe, Xs[sp]) for sp in parts[1:]}}
    del Xs
    gc.collect()

    qp.stats["mean_psi_vs_train"] = {
        "validation": _mean_psi(Xt["train"], Xt["validation"]),
        "test": _mean_psi(Xt["train"], Xt["test"]),
    }
    LOG.info("QP-ZOP v2 PSI vs train: val=%.4f test=%.4f", qp.stats["mean_psi_vs_train"]["validation"], qp.stats["mean_psi_vs_train"]["test"])

    mc_classes = sorted(np.unique(ym["train"].astype(str)).tolist())
    c2i = {c: i for i, c in enumerate(mc_classes)}
    ym_i = {sp: np.array([c2i[str(c)] for c in ym[sp]], dtype=np.int64) for sp in parts[:4]}
    yb_i = {sp: yb[sp].astype(np.int64) for sp in parts[:4]}

    out: dict[str, Any] = {"split_stats": qp.stats, "models": {}, "exchangeability_500trials": {}}
    for key, task in [("rf/multiclass", "multiclass"), ("lgbm_sqrt/multiclass", "multiclass"), ("rf/binary", "binary"), ("lgbm/binary", "binary")]:
        ytr = ym_i["train"] if task == "multiclass" else yb_i["train"]
        yca = ym_i["calibration"] if task == "multiclass" else yb_i["calibration"]
        yte = ym_i["test"] if task == "multiclass" else yb_i["test"]
        cls_l = mc_classes if task == "multiclass" else ["0", "1"]

        if key.startswith("rf"):
            clf = RandomForestClassifier(n_estimators=100, max_depth=18, max_samples=0.1, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
            clf.fit(Xt["train"], ytr)
        elif key.startswith("lgbm_sqrt"):
            clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, n_jobs=-1, random_state=42, verbose=-1)
            clf.fit(Xt["train"], ytr, sample_weight=_sqrt_weights(ytr, len(cls_l)))
        else:
            clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1)
            clf.fit(Xt["train"], ytr)

        p_ca = clf.predict_proba(Xt["calibration"]).astype(np.float32)
        p_te = clf.predict_proba(Xt["test"]).astype(np.float32)
        p_un = clf.predict_proba(Xt["unknown_holdout"]).astype(np.float32)
        c_ca, c_te = (p_ca.argmax(1) == yca).astype(np.float64), (p_te.argmax(1) == yte).astype(np.float64)
        m_ca, m_te = max_softmax_probability(p_ca), max_softmax_probability(p_te)
        e_te, e_un = predictive_entropy(p_te), predictive_entropy(p_un)
        fc = conformal_risk_control_threshold(m_ca, c_ca, alpha=0.01)
        ce = fit_ce_crc(m_ca, c_ca, pr["calibration"], alpha=0.01)
        rec = {
            "mcc": float(matthews_corrcoef(yte, p_te.argmax(1))),
            "macro_f1": float(f1_score(yte, p_te.argmax(1), average="macro", zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(yte, p_te.argmax(1))),
            "weighted_f1": float(f1_score(yte, p_te.argmax(1), average="weighted", zero_division=0)),
            "err_auroc_ent": float(roc_auc_score((1 - c_te).astype(int), e_te)),
            "ood_ent_auroc": float(roc_auc_score(np.concatenate([np.zeros(len(e_te)), np.ones(len(e_un))]), np.concatenate([e_te, e_un]))),
            "flow_crc_test": evaluate_pair_risk(m_te, c_te, pr["test"], fc["lambda_hat"]),
            "ce_crc_test": evaluate_pair_risk(m_te, c_te, pr["test"], ce["lambda_hat"]),
        }
        if task == "multiclass":
            p, r, f1, sup = precision_recall_fscore_support(yte, p_te.argmax(1), labels=list(range(len(cls_l))), zero_division=0)
            rec["per_class_s42"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, c in enumerate(cls_l)}
        out["models"][key] = rec
        out["exchangeability_500trials"][key] = {
            str(a): verify_exchangeability_trials(
                np.concatenate([m_ca, m_te]), np.concatenate([c_ca, c_te]),
                np.concatenate([pr["calibration"], pr["test"]]),
                alpha=a, n_trials=500, seed=42,
            )
            for a in (0.005, 0.01, 0.02, 0.05)
        }
        LOG.info("  v2 %s: MCC=%.4f MacroF1=%.4f OOD=%.4f | FlowCRC pair_r=%.4f cov=%.3f | CE-CRC pair_r=%.4f cov=%.3f",
                 key, rec["mcc"], rec["macro_f1"], rec["ood_ent_auroc"],
                 rec["flow_crc_test"]["pair_uncond_risk_mean"], rec["flow_crc_test"]["flow_coverage"],
                 rec["ce_crc_test"]["pair_uncond_risk_mean"], rec["ce_crc_test"]["flow_coverage"])

    out["elapsed_sec"] = float(time.time() - t0)
    write_json(out, cfg.path("metrics_dir") / "path_b_ton_qpv2.json")
    LOG.info("QP-ZOP v2 complete in %.1f min", out["elapsed_sec"] / 60.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
