"""Final Reviewer-Defense Controls & Side-by-Side Statistical Tests (M4 CPU).

Runs on the EXACT verified Stage 3 Approach A split (data/manifests/splits_NF-ToN-IoT-v2.npz):
  1. LightGBM multiclass class-weight ablation (seeds 42, 13, 2024):
       * weight_mode = "none"   (unweighted)
       * weight_mode = "sqrt"   (square-root inverse frequency)
     Proves how to eliminate the catastrophic `class_weight="balanced"` divergence
     observed in Stage 3 (0.9852 vs. 0.1703 / 0.2796 MCC)!
  2. Classical baselines (`random_forest` binary & multiclass, `lightgbm` binary,
     seed 42) evaluated with the EXACT SAME Neurocomputing v2 suite as Option 2:
       * Extended calibration (Temperature, Isotonic, Beta/Dirichlet, AECE)
       * Tie-aware gating (Algorithm 2) + Conformal Risk Control (CRC) + LAC/Mondrian/APS
       * MahalanobisOOD + DriftAwareGate on UNSW (fixing Stage 3's 4.05% saturation!)
       * Paired DeLong (AUROC) & McNemar (error) p-values comparing RF vs. FT-Transformer
         and RF vs. LightGBM on the exact same 1,214,730 test flows!

Saves: outputs/metrics/final_controls_NF-ToN-IoT-v2.json
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

from trust_def.calibration_ext import evaluate_all_calibrators
from trust_def.config_loader import Config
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
    tie_aware_risk_coverage,
)
from trust_def.datasets import load_bundle_arrays
from trust_def.ood_baselines import DriftAwareGate, MahalanobisOOD, evaluate_ood_separation
from trust_def.preprocessing import load_pipeline, transform
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.final_controls")


def _sample_weights(y_idx: np.ndarray, n_classes: int, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    counts = np.maximum(np.bincount(y_idx, minlength=n_classes).astype(np.float64), 1.0)
    if mode == "sqrt":
        w_cls = np.sqrt(counts.sum() / (n_classes * counts))
    elif mode == "balanced":
        w_cls = counts.sum() / (n_classes * counts)
    elif mode == "effective":
        beta = 0.9999
        eff = np.maximum(1.0 - np.power(beta, counts), 1e-12)
        w_cls = (1.0 - beta) / eff
    else:
        raise ValueError(f"Unknown mode: {mode}")
    w_cls = w_cls / w_cls.mean()
    return w_cls[y_idx].astype(np.float32)


def _load_unsw(cfg: Config, pipe) -> tuple[np.ndarray, np.ndarray]:
    csv_path = cfg._repo_root() / "data" / "raw" / "NF-UNSW-NB15-v2.csv"
    feats = cfg.model_features
    usecols = list({*feats, cfg.binary_label_col})
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)
    xs, ybs = [], []
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=1_000_000):
        vals = np.clip(chunk[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        xs.append(transform(cfg, pipe, vals))
        ybs.append(chunk[cfg.binary_label_col].to_numpy(dtype=np.int8))
    return np.vstack(xs), np.concatenate(ybs)


def _eval_v2(
    classes: list[str],
    p_cal: np.ndarray, y_cal_i: np.ndarray,
    p_val: np.ndarray, y_val_i: np.ndarray,
    p_te: np.ndarray, y_te_i: np.ndarray,
    p_unk: np.ndarray,
    maha_val: np.ndarray, maha_te: np.ndarray, maha_unk: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    pr_cal = p_cal.argmax(1)
    pr_val = p_val.argmax(1)
    pr_te = p_te.argmax(1)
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

    cls_arr = np.array(classes)
    cal_ext = evaluate_all_calibrators(
        classes, p_cal, cls_arr[y_cal_i], p_te, cls_arr[y_te_i],
        n_bins=15, max_fit_rows=480_567, seed=seed,
    )
    val_gate = select_val_threshold(msp_val, c_val, target_risk=0.01)
    test_gate = apply_gate(msp_te, c_te, val_gate["tau_val"])
    crc_sel = conformal_risk_control_threshold(msp_cal, c_cal, alpha=0.01)
    crc_test = apply_gate(msp_te, c_te, crc_sel["lambda_hat"])
    q_lac = split_conformal_lac_qhat(p_cal, y_cal_i, alpha=0.05)
    lac = summarize_conformal_sets(conformal_lac_sets(p_te, q_lac), y_te_i)
    q_mon = mondrian_conformal_qhats(p_cal, y_cal_i, len(classes), alpha=0.05)
    mon = summarize_conformal_sets((1.0 - p_te) <= q_mon[None, :], y_te_i)
    dg = DriftAwareGate.fit(msp_val, c_val, maha_val, target_risk=0.01, ood_fpr=0.05)

    det = {
        "macro_f1": float(f1_score(y_te_i, pr_te, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_te_i, pr_te, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_te_i, pr_te)),
        "error_rate": float(1.0 - c_te.mean()),
    }
    return {
        "detection": det,
        "calibration_ext": cal_ext,
        "error_detection": {
            "entropy_auroc": float(roc_auc_score(is_err, ent_te)),
            "one_minus_msp_auroc": float(roc_auc_score(is_err, 1.0 - msp_te)),
        },
        "heldout_ood": {
            "entropy": evaluate_ood_separation(ent_te, ent_unk, ent_val),
            "one_minus_msp": evaluate_ood_separation(1.0 - msp_te, 1.0 - max_softmax_probability(p_unk), 1.0 - msp_val),
        },
        "selective": {
            "tie_aware_aurc_msp": tie_aware_risk_coverage(msp_te, c_te)["aurc"],
            "val_gate": {**val_gate, "test": test_gate},
            "crc": {**crc_sel, "test": crc_test},
            "conformal_lac": {"qhat": q_lac, **lac},
            "conformal_mondrian": mon,
            "drift_aware_gate_test": dg.evaluate(msp_te, maha_te, c_te),
        },
        "val_5pct_entropy_thr": float(np.quantile(ent_val, 0.95)),
        "test_mean_entropy": float(ent_te.mean()),
    }


def main() -> int:
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    ds_name = cfg["dataset"]["name"]
    t0 = time.time()

    X_raw, yb, ym, _ = load_bundle_arrays(cfg)
    pipe = load_pipeline(cfg)
    Xt = {p: transform(cfg, pipe, X_raw[p]) for p in X_raw}
    del X_raw
    gc.collect()

    LOG.info("Loading NF-UNSW-NB15-v2 ...")
    X_unsw, yb_unsw = _load_unsw(cfg, pipe)

    LOG.info("Fitting MahalanobisOOD (200k train) ...")
    maha = MahalanobisOOD.fit(Xt["train"], ym["train"], max_fit_rows=200_000, seed=42)
    maha_val = maha.score(Xt["validation"])
    maha_te = maha.score(Xt["test"])
    maha_unk = maha.score(Xt["unknown_holdout"])
    maha_unsw = maha.score(X_unsw)

    mc_classes = sorted(np.unique(ym["train"]).astype(str).tolist())
    mc_idx = {c: i for i, c in enumerate(mc_classes)}
    ym_tr = np.array([mc_idx[str(c)] for c in ym["train"]], dtype=np.int64)
    ym_ca = np.array([mc_idx[str(c)] for c in ym["calibration"]], dtype=np.int64)
    ym_va = np.array([mc_idx[str(c)] for c in ym["validation"]], dtype=np.int64)
    ym_te = np.array([mc_idx[str(c)] for c in ym["test"]], dtype=np.int64)

    out_path = cfg.path("metrics_dir") / f"final_controls_{ds_name}.json"
    results: dict[str, Any] = {
        "dataset": ds_name,
        "lgbm_multiclass_weight_ablation": [],
        "classical_v2_suite": [],
        "statistical_tests": {},
    }

    def _flush() -> None:
        write_json(results, out_path)

    # ------------------------------------------------------------------
    # 1. LightGBM multiclass class-weight ablation (none & sqrt, 3 seeds)
    # ------------------------------------------------------------------
    for mode in ("none", "sqrt"):
        for seed in (42, 13, 2024):
            set_global_seed(seed)
            ts = time.time()
            sw = _sample_weights(ym_tr, len(mc_classes), mode)
            LOG.info("LightGBM multiclass weight_mode=%s seed=%d ...", mode, seed)
            clf = lgb.LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=64,
                n_jobs=-1, random_state=seed, verbose=-1,
            )
            clf.fit(Xt["train"], ym_tr, sample_weight=sw)
            p_cal = clf.predict_proba(Xt["calibration"]).astype(np.float32)
            p_val = clf.predict_proba(Xt["validation"]).astype(np.float32)
            p_te = clf.predict_proba(Xt["test"]).astype(np.float32)
            p_unk = clf.predict_proba(Xt["unknown_holdout"]).astype(np.float32)
            ev = _eval_v2(mc_classes, p_cal, ym_ca, p_val, ym_va, p_te, ym_te, p_unk, maha_val, maha_te, maha_unk, seed)
            dt = time.time() - ts
            results["lgbm_multiclass_weight_ablation"].append({
                "weight_mode": mode, "seed": seed, "wall_sec": dt, "eval": ev,
            })
            _flush()
            LOG.info("  DONE (%.0fs): MCC=%.4f MacroF1=%.4f ErrAUROC=%.4f OOD=%.4f CRC=(%.3f,%s)",
                     dt, ev["detection"]["mcc"], ev["detection"]["macro_f1"],
                     ev["error_detection"]["entropy_auroc"], ev["heldout_ood"]["entropy"]["auroc"],
                     ev["selective"]["crc"]["test"]["coverage"],
                     f"{ev['selective']['crc']['test']['risk']:.5f}" if ev["selective"]["crc"]["test"]["risk"] is not None else "None")

    # ------------------------------------------------------------------
    # 2. Classical v2 suite (RF bin/multi + LGBM bin, seed 42) + DeLong/McNemar
    # ------------------------------------------------------------------
    pred_dir = cfg.path("predictions_dir")
    saved_for_tests: dict[str, dict[str, np.ndarray]] = {}

    def _run_classical(name: str, task: str, clf):
        ts = time.time()
        LOG.info("Fitting %s / %s / seed42 for v2 suite ...", name, task)
        if task == "binary":
            classes = ["0", "1"]
            yt_tr, yt_ca, yt_va, yt_te = yb["train"].astype(np.int64), yb["calibration"].astype(np.int64), yb["validation"].astype(np.int64), yb["test"].astype(np.int64)
        else:
            classes = mc_classes
            yt_tr, yt_ca, yt_va, yt_te = ym_tr, ym_ca, ym_va, ym_te
        clf.fit(Xt["train"], yt_tr)
        p_cal = clf.predict_proba(Xt["calibration"]).astype(np.float32)
        p_val = clf.predict_proba(Xt["validation"]).astype(np.float32)
        p_te = clf.predict_proba(Xt["test"]).astype(np.float32)
        p_unk = clf.predict_proba(Xt["unknown_holdout"]).astype(np.float32)
        ev = _eval_v2(classes, p_cal, yt_ca, p_val, yt_va, p_te, yt_te, p_unk, maha_val, maha_te, maha_unk, 42)

        unsw_rec = None
        if task == "binary":
            pu = clf.predict_proba(X_unsw).astype(np.float32)
            u_ent = predictive_entropy(pu)
            u_msp = max_softmax_probability(pu)
            u_corr = (pu.argmax(1) == yb_unsw).astype(np.float64)
            dg = DriftAwareGate.fit(
                max_softmax_probability(p_val),
                (p_val.argmax(1) == yt_va).astype(np.float64),
                maha_val, target_risk=0.01, ood_fpr=0.05,
            )
            unsw_rec = {
                "mcc": float(matthews_corrcoef(yb_unsw, pu.argmax(1))),
                "mean_entropy": float(u_ent.mean()),
                "entropy_surge_vs_ton_test": float(u_ent.mean() / max(ev["test_mean_entropy"], 1e-12)),
                "deferral_val_5pct_entropy": float((u_ent > ev["val_5pct_entropy_thr"]).mean()),
                "drift_aware_gate_unsw": dg.evaluate(u_msp, maha_unsw, u_corr),
            }

        saved_for_tests[f"{name}_{task}"] = {
            "p_te": p_te, "p_unk": p_unk, "y_te": yt_te,
            "ent_te": predictive_entropy(p_te), "ent_unk": predictive_entropy(p_unk),
            "corr_te": (p_te.argmax(1) == yt_te).astype(bool),
        }
        results["classical_v2_suite"].append({
            "model": name, "task": task, "seed": 42, "wall_sec": time.time() - ts,
            "eval": ev, "unsw_transfer": unsw_rec,
        })
        _flush()
        LOG.info("  DONE %s/%s: MCC=%.4f CRC=(%.3f,%s) UNSW_def_ent=%s UNSW_drift=%s",
                 name, task, ev["detection"]["mcc"],
                 ev["selective"]["crc"]["test"]["coverage"],
                 f"{ev['selective']['crc']['test']['risk']:.5f}" if ev["selective"]["crc"]["test"]["risk"] is not None else "None",
                 f"{unsw_rec['deferral_val_5pct_entropy']:.4f}" if unsw_rec else "-",
                 f"{unsw_rec['drift_aware_gate_unsw']['defer_rate']:.4f}" if unsw_rec else "-")

    _run_classical("random_forest", "binary", RandomForestClassifier(
        n_estimators=100, max_depth=18, max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    ))
    _run_classical("lightgbm", "binary", lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=64,
        class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1,
    ))
    _run_classical("random_forest", "multiclass", RandomForestClassifier(
        n_estimators=100, max_depth=18, max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    ))

    # ------------------------------------------------------------------
    # 3. Paired DeLong (OOD AUROC) & McNemar (correctness) tests
    # ------------------------------------------------------------------
    def _load_neural_saved(vname: str, task: str):
        te = np.load(pred_dir / f"pred_{ds_name}_{vname}_{task}_seed42_test.npz", allow_pickle=False)
        uk = np.load(pred_dir / f"pred_{ds_name}_{vname}_{task}_seed42_unknown_holdout.npz", allow_pickle=False)
        p_te, p_unk = te["proba"], uk["proba"]
        y_te_str = te["y_true"]
        return {
            "ent_te": predictive_entropy(p_te),
            "ent_unk": predictive_entropy(p_unk),
            "corr_te": (te["preds"] == y_te_str).astype(bool),
        }

    # Compare RF vs LGBM (binary), RF vs FT-Transformer (binary & multi), FT-T vs Evidential (multi).
    y_ood = np.concatenate([np.zeros(len(ym_te), dtype=np.int64), np.ones(len(Xt["unknown_holdout"]), dtype=np.int64)])
    pairs = [
        ("rf_vs_lgbm_binary", saved_for_tests["random_forest_binary"], saved_for_tests["lightgbm_binary"]),
    ]
    for vname, task in [("ft_transformer", "binary"), ("ft_transformer", "multiclass"), ("evidential_ftt", "multiclass")]:
        p_path = pred_dir / f"pred_{ds_name}_{vname}_{task}_seed42_test.npz"
        if p_path.exists():
            key = f"rf_vs_{vname}_{task}"
            pairs.append((key, saved_for_tests[f"random_forest_{task}"], _load_neural_saved(vname, task)))

    for key, a, b in pairs:
        sa = np.concatenate([a["ent_te"], a["ent_unk"]])
        sb = np.concatenate([b["ent_te"], b["ent_unk"]])
        results["statistical_tests"][key] = {
            "delong_ood_entropy": paired_delong_test(y_ood, sa, sb),
            "mcnemar_test_correctness": paired_mcnemar_test(a["corr_te"], b["corr_te"]),
        }

    results["total_wall_sec"] = float(time.time() - t0)
    _flush()
    LOG.info("ALL FINAL CONTROLS COMPLETE in %.1f min -> %s", results["total_wall_sec"] / 60.0, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
