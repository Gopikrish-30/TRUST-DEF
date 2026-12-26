"""Option 2 Training & Full Evaluation Runner (FT-Transformer + Evidential + Flow-Text CLIP).

Strictly reuses the verified Stage 3 Approach A split (exact match to PDF Table 4 & 6)
and trains ONLY the new Option 2 neural models — zero classical retraining required.

All evaluation splits run at 100.0% full scale:
  * calibration:     480,567 flows
  * validation:    1,669,076 flows
  * test:          1,214,730 flows
  * unknown_holdout: 1,397,074 flows (0/256 host-pair overlap)
  * NF-UNSW-NB15-v2: 2,390,275 flows (zero-shot cross-dataset transfer)

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_option2_m4.py --seeds 42 --train-cap 1000000 --epochs 6
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

from trust_def.attack_descriptions import TEMPLATES, descriptions_sha256, get_descriptions
from trust_def.calibration_ext import evaluate_all_calibrators
from trust_def.config_loader import Config
from trust_def.conformal import (
    apply_gate,
    conformal_aps_qhat,
    conformal_aps_sets,
    conformal_lac_sets,
    conformal_risk_control_threshold,
    mondrian_conformal_qhats,
    select_val_threshold,
    split_conformal_lac_qhat,
    summarize_conformal_sets,
    tie_aware_risk_coverage,
)
from trust_def.datasets import load_bundle_arrays
from trust_def.flow_text_clip import (
    FlowTextConfig,
    evaluate_prompt_sensitivity,
    train_flow_text,
    zero_shot_predict,
)
from trust_def.ood_baselines import DriftAwareGate, MahalanobisOOD, energy_score, evaluate_ood_separation
from trust_def.preprocessing import fit_transform_train, load_pipeline, save_pipeline, transform
from trust_def.train_neural import (
    NeuralTrainConfig,
    deep_ensemble_uncertainty,
    predict_neural,
    select_device,
    train_ft_transformer,
)
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.option2")

TON_ALL = ["Benign", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
UNSW_ALL = ["Benign", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"]


def load_bge_cache(cache_path: Path):
    cached = dict(np.load(cache_path, allow_pickle=False))
    lookup: dict[str, np.ndarray] = {}
    for tpl in TEMPLATES:
        for c, vec in zip(TON_ALL, cached[f"ton_{tpl}"]):
            lookup[get_descriptions("NF-ToN-IoT-v2", [c], tpl)[0]] = vec
        for c, vec in zip(UNSW_ALL, cached[f"unsw_{tpl}"]):
            lookup[get_descriptions("NF-UNSW-NB15-v2", [c], tpl)[0]] = vec

    def text_fn(ts: list[str]) -> np.ndarray:
        return np.stack([lookup[t] for t in ts], axis=0).astype(np.float32)

    return text_fn


def rare_preserving_subsample(
    y_mc: np.ndarray, cap: int, seed: int = 42, min_keep_all: int = 50_000
) -> np.ndarray:
    """Keep 100% of rare classes (<= min_keep_all rows), stratify-sample the rest."""
    if cap <= 0 or cap >= len(y_mc):
        return np.arange(len(y_mc), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_mc, return_counts=True)
    keep: list[np.ndarray] = []
    large_idx: list[np.ndarray] = []
    used = 0
    for c, cnt in zip(classes, counts):
        idx = np.where(y_mc == c)[0]
        if cnt <= min_keep_all:
            keep.append(idx)
            used += len(idx)
        else:
            large_idx.append(idx)
    rem = max(cap - used, 0)
    total_large = sum(len(a) for a in large_idx)
    for idx in large_idx:
        take = max(1, int(round(rem * (len(idx) / total_large))))
        take = min(take, len(idx))
        keep.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(keep).astype(np.int64))


def load_unsw_transformed(cfg: Config, pipe) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream NF-UNSW-NB15-v2.csv using source train-only preprocessor (overflow-safe)."""
    unsw_csv = cfg._repo_root() / "data" / "raw" / "NF-UNSW-NB15-v2.csv"
    feats = cfg.model_features
    usecols = list({*feats, cfg.binary_label_col, cfg.multiclass_label_col})
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)
    xs, ybs, yms = [], [], []
    for chunk in pd.read_csv(unsw_csv, usecols=usecols, chunksize=1_000_000):
        vals = np.clip(chunk[feats].to_numpy(dtype=np.float64, copy=False), f32_min, f32_max).astype(np.float32)
        xs.append(transform(cfg, pipe, vals))
        ybs.append(chunk[cfg.binary_label_col].to_numpy(dtype=np.int8))
        yms.append(chunk[cfg.multiclass_label_col].astype(str).to_numpy())
    return np.vstack(xs), np.concatenate(ybs), np.concatenate(yms)


def evaluate_predictions(
    classes: list[str],
    task: str,
    p_cal: np.ndarray, z_cal: np.ndarray, y_cal: np.ndarray,
    p_val: np.ndarray, z_val: np.ndarray, y_val: np.ndarray,
    p_te: np.ndarray, z_te: np.ndarray, y_te: np.ndarray,
    p_unk: np.ndarray, z_unk: np.ndarray,
    vac_val: np.ndarray | None = None,
    vac_te: np.ndarray | None = None,
    vac_unk: np.ndarray | None = None,
    max_cos_val: np.ndarray | None = None,
    max_cos_te: np.ndarray | None = None,
    max_cos_unk: np.ndarray | None = None,
    ood_maha_val: np.ndarray | None = None,
    ood_maha_te: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cls_idx = {c: i for i, c in enumerate(classes)}
    yc_i = np.array([cls_idx[str(c)] for c in y_cal], dtype=np.int64)
    yv_i = np.array([cls_idx[str(c)] for c in y_val], dtype=np.int64)
    yt_i = np.array([cls_idx[str(c)] for c in y_te], dtype=np.int64)

    preds_val = p_val.argmax(axis=1)
    preds_te = p_te.argmax(axis=1)
    preds_cal = p_cal.argmax(axis=1)
    corr_cal = (preds_cal == yc_i).astype(np.float64)
    corr_val = (preds_val == yv_i).astype(np.float64)
    corr_te = (preds_te == yt_i).astype(np.float64)

    # 1. Base detection metrics
    det: dict[str, Any] = {
        "macro_f1": float(f1_score(yt_i, preds_te, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt_i, preds_te, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(yt_i, preds_te)),
        "error_rate": float(1.0 - corr_te.mean()),
    }
    if len(classes) == 2:
        det["auroc"] = float(roc_auc_score(yt_i, p_te[:, 1]))
        det["auprc"] = float(average_precision_score(yt_i, p_te[:, 1]))

    # 2. Extended calibration (uses TRUE pre-softmax logits!)
    cal_ext = evaluate_all_calibrators(
        classes, p_cal, y_cal.astype(str), p_te, y_te.astype(str),
        logits_cal=z_cal, logits_test=z_te, n_bins=15, max_fit_rows=480_567, seed=seed,
    )

    # 3. Error detection AUROC (entropy, 1-MSP, energy, vacuity)
    is_err = (1.0 - corr_te).astype(int)
    err_det: dict[str, Any] = {}
    ent_te = predictive_entropy(p_te)
    ent_val = predictive_entropy(p_val)
    ent_unk = predictive_entropy(p_unk)
    msp_val = max_softmax_probability(p_val)
    msp_te = max_softmax_probability(p_te)
    msp_unk = max_softmax_probability(p_unk)
    en_val = energy_score(z_val)
    en_te = energy_score(z_te)
    en_unk = energy_score(z_unk)

    for sname, ste in [("entropy", ent_te), ("one_minus_msp", 1.0 - msp_te), ("energy", en_te)]:
        err_det[sname] = {
            "auroc": float(roc_auc_score(is_err, ste)),
            "auprc": float(average_precision_score(is_err, ste)),
        }
    if vac_te is not None:
        err_det["evidential_vacuity"] = {
            "auroc": float(roc_auc_score(is_err, vac_te)),
            "auprc": float(average_precision_score(is_err, vac_te)),
        }

    # Top-k% error capture via 1-MSP
    ord_msp = np.argsort(-(1.0 - msp_te))
    tot_err = max(float(is_err.sum()), 1.0)
    top_k = {f"top_{k}pct_capture_1m_msp": float(is_err[ord_msp[: int(len(is_err) * k / 100)]].sum() / tot_err) for k in (1, 5, 10, 20)}

    # 4. Tie-aware selective gate (Algorithm 2) + CRC + Conformal sets
    val_gate = select_val_threshold(msp_val, corr_val, target_risk=0.01)
    test_gate = apply_gate(msp_te, corr_te, val_gate["tau_val"])
    curve = tie_aware_risk_coverage(msp_te, corr_te)
    crc_sel = conformal_risk_control_threshold(max_softmax_probability(p_cal), corr_cal, alpha=0.01)
    crc_test = apply_gate(msp_te, corr_te, crc_sel["lambda_hat"])
    q_lac = split_conformal_lac_qhat(p_cal, yc_i, alpha=0.05)
    lac = summarize_conformal_sets(conformal_lac_sets(p_te, q_lac), yt_i)
    q_mon = mondrian_conformal_qhats(p_cal, yc_i, len(classes), alpha=0.05)
    mon = summarize_conformal_sets((1.0 - p_te) <= q_mon[None, :], yt_i)
    q_aps = conformal_aps_qhat(p_cal, yc_i, alpha=0.05)
    aps = summarize_conformal_sets(conformal_aps_sets(p_te, q_aps), yt_i)

    # 5. Held-out OOD separation (dos + injection, 0/256 host-pair overlap)
    ood = {
        "entropy": evaluate_ood_separation(ent_te, ent_unk, ent_val),
        "one_minus_msp": evaluate_ood_separation(1.0 - msp_te, 1.0 - msp_unk, 1.0 - msp_val),
        "energy": evaluate_ood_separation(en_te, en_unk, en_val),
    }
    if vac_te is not None and vac_unk is not None and vac_val is not None:
        ood["evidential_vacuity"] = evaluate_ood_separation(vac_te, vac_unk, vac_val)
    if max_cos_te is not None and max_cos_unk is not None and max_cos_val is not None:
        ood["neg_max_cosine"] = evaluate_ood_separation(-max_cos_te, -max_cos_unk, -max_cos_val)

    # 6. Drift-aware gate (MSP + Mahalanobis) on in-distribution test
    drift_gate_test = None
    if ood_maha_val is not None and ood_maha_te is not None:
        dg = DriftAwareGate.fit(msp_val, corr_val, ood_maha_val, target_risk=0.01, ood_fpr=0.05)
        drift_gate_test = dg.evaluate(msp_te, ood_maha_te, corr_te)

    return {
        "detection": det,
        "calibration_ext": cal_ext,
        "error_detection": err_det,
        "top_k_error_capture": top_k,
        "selective": {
            "tie_aware_aurc_msp": curve["aurc"],
            "val_gate": {**val_gate, "test": test_gate},
            "crc": {**crc_sel, "test": crc_test},
            "conformal_lac": {"qhat": q_lac, **lac},
            "conformal_mondrian": mon,
            "conformal_aps": {"qhat": q_aps, **aps},
            "drift_aware_gate_test": drift_gate_test,
        },
        "heldout_ood": ood,
        "test_mean_entropy": float(ent_te.mean()),
        "val_5pct_entropy_thr": float(np.quantile(ent_val, 0.95)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/neurocomputing_v2.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--train-cap", type=int, default=1_000_000, help="0 = full 6.64M rows")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--d-token", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    set_global_seed(args.seeds[0])
    dev = select_device(args.device)
    ds_name = cfg["dataset"]["name"]
    LOG.info("Device: %s | seeds=%s | train_cap=%d | epochs=%d | d=%d l=%d bs=%d",
             dev, args.seeds, args.train_cap, args.epochs, args.d_token, args.n_layers, args.batch_size)

    t0 = time.time()
    X_raw, yb_all, ym_all, idx_all = load_bundle_arrays(cfg)
    pipe_path = cfg.path("processed_dir") / f"preprocessor_{ds_name}.joblib"
    if pipe_path.exists():
        LOG.info("Reusing preprocessor: %s", pipe_path)
        pipe = load_pipeline(cfg)
        Xt = {p: transform(cfg, pipe, X_raw[p]) for p in X_raw}
    else:
        LOG.info("Fitting train-only preprocessor on ALL %d train rows ...", len(X_raw["train"]))
        pipe, x_tr = fit_transform_train(cfg, X_raw["train"])
        save_pipeline(cfg, pipe)
        Xt = {"train": x_tr}
        for p in X_raw:
            if p != "train":
                Xt[p] = transform(cfg, pipe, X_raw[p])
    del X_raw
    gc.collect()

    LOG.info("Loading NF-UNSW-NB15-v2 (2.39M rows) with source preprocessor ...")
    X_unsw, yb_unsw, ym_unsw = load_unsw_transformed(cfg, pipe)

    # Fit shared Mahalanobis OOD detector on train subsample for DriftAwareGate.
    LOG.info("Fitting MahalanobisOOD baseline on train features (200k subsample) ...")
    maha = MahalanobisOOD.fit(Xt["train"], ym_all["train"], max_fit_rows=200_000, seed=42)
    maha_val = maha.score(Xt["validation"])
    maha_te = maha.score(Xt["test"])
    maha_unk = maha.score(Xt["unknown_holdout"])
    maha_unsw = maha.score(X_unsw)
    maha_summary = {
        "heldout_dos_inj": evaluate_ood_separation(maha_te, maha_unk, maha_val),
        "unsw_shift": evaluate_ood_separation(maha_te, maha_unsw, maha_val),
    }
    LOG.info("Mahalanobis OOD AUROC: holdout=%.4f | UNSW=%.4f",
             maha_summary["heldout_dos_inj"]["auroc"], maha_summary["unsw_shift"]["auroc"])

    # Deterministic rare-preserving training subset (eval stays 100.0% full!)
    sub_idx = rare_preserving_subsample(ym_all["train"], args.train_cap, seed=42)
    X_tr_sub = Xt["train"][sub_idx]
    yb_tr_sub = yb_all["train"][sub_idx]
    ym_tr_sub = ym_all["train"][sub_idx]
    LOG.info("Train subset: %d / %d rows (rare classes 100%% retained)", len(sub_idx), len(Xt["train"]))
    del Xt["train"]
    gc.collect()

    pred_dir = cfg.path("predictions_dir")
    mdir = cfg.path("processed_dir") / "models"
    pred_dir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    out_json = cfg.path("metrics_dir") / f"option2_results_{ds_name}.json"

    existing_json = {}
    if out_json.exists():
        import json as _json
        try:
            existing_json = _json.loads(out_json.read_text())
        except Exception:
            existing_json = {}
    done_models = {(m["model"], m["task"], int(m["seed"])): m for m in existing_json.get("models", [])}
    done_ft = {(m["variant"], int(m["seed"])): m for m in existing_json.get("flow_text", [])}

    summary: dict[str, Any] = {
        "dataset": ds_name,
        "device": str(dev),
        "train_cap": args.train_cap,
        "n_train_used": int(len(sub_idx)),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "d_token": args.d_token,
        "n_layers": args.n_layers,
        "seeds": args.seeds,
        "descriptions_sha256": descriptions_sha256(),
        "mahalanobis_feature_ood": maha_summary,
        "models": list(done_models.values()),
        "flow_text": list(done_ft.values()),
    }

    def _flush() -> None:
        write_json(summary, out_json)

    _flush()

    # ------------------------------------------------------------------
    # Part A: FT-Transformer + Evidential FT-Transformer (binary & multi)
    # ------------------------------------------------------------------
    variants = [
        ("ft_transformer", False, "ce"),
        ("evidential_ftt", True, "evidential"),
    ]
    for task in ("binary", "multiclass"):
        y_tr_raw = yb_tr_sub if task == "binary" else ym_tr_sub
        y_va_raw = yb_all["validation"] if task == "binary" else ym_all["validation"]
        y_ca_raw = yb_all["calibration"] if task == "binary" else ym_all["calibration"]
        y_te_raw = yb_all["test"] if task == "binary" else ym_all["test"]
        classes = sorted(np.unique(y_tr_raw).astype(str).tolist())
        cls_idx = {c: i for i, c in enumerate(classes)}
        y_tr = np.array([cls_idx[str(c)] for c in y_tr_raw], dtype=np.int64)
        y_va = np.array([cls_idx[str(c)] for c in y_va_raw], dtype=np.int64)

        for vname, is_ev, loss_name in variants:
            ncfg = NeuralTrainConfig(
                d_token=args.d_token, n_heads=4, n_layers=args.n_layers, dropout=0.1,
                evidential=is_ev, loss=loss_name, class_weight_mode="sqrt",
                batch_size=args.batch_size, epochs=args.epochs, lr=1e-3, anneal_epochs=max(args.epochs // 2, 1),
                device=str(dev),
            )
            ens_probas = []
            for seed in args.seeds:
                if (vname, task, int(seed)) in done_models:
                    LOG.info("=== Skipping completed %s | %s | seed=%d ===", vname, task, seed)
                    continue
                ckpt = mdir / f"{ds_name}_{vname}_{task}_seed{seed}.pt"
                part_paths = {p: pred_dir / f"pred_{ds_name}_{vname}_{task}_seed{seed}_{p}.npz"
                              for p in ("calibration", "validation", "test", "unknown_holdout")}
                if ckpt.exists() and all(pp.exists() for pp in part_paths.values()):
                    LOG.info("=== Evaluating cached %s | %s | seed=%d ===", vname, task, seed)
                    from trust_def.train_neural import FTTransformerClassifier
                    saved = torch.load(ckpt, map_location=dev)
                    model = FTTransformerClassifier(
                        n_features=X_tr_sub.shape[1], n_classes=len(classes),
                        d_token=ncfg.d_token, n_heads=ncfg.n_heads, n_layers=ncfg.n_layers,
                        dropout=ncfg.dropout, evidential=is_ev,
                    ).to(dev)
                    model.load_state_dict(saved["state_dict"])
                    outs = {}
                    for p, pp in part_paths.items():
                        with np.load(pp, allow_pickle=False) as d:
                            outs[p] = {k: d[k] for k in ("proba", "logits") if k in d.files}
                            if "vacuity" in d.files:
                                outs[p]["vacuity"] = d["vacuity"]
                    fit_sec = 0.0
                    meta = {"best_val_nll": None, "resumed_from_cache": True}
                else:
                    ts = time.time()
                    LOG.info("=== Training %s | %s | seed=%d ===", vname, task, seed)
                    model, meta = train_ft_transformer(X_tr_sub, y_tr, Xt["validation"], y_va, len(classes), ncfg, seed=seed)
                    fit_sec = time.time() - ts
                    torch.save({"state_dict": model.state_dict(), "classes": classes, "config": ncfg.__dict__}, ckpt)

                    outs = {p: predict_neural(model, Xt[p], batch_size=args.batch_size * 2, device=dev)
                            for p in ("calibration", "validation", "test", "unknown_holdout")}
                    for p, po in outs.items():
                        preds_lbl = np.array([classes[i] for i in po["proba"].argmax(axis=1)], dtype=str)
                        y_raw = (yb_all[p] if task == "binary" else ym_all[p]).astype(str)
                        sd = {"proba": po["proba"], "logits": po["logits"], "preds": preds_lbl, "y_true": y_raw, "index": idx_all[p]}
                        if "vacuity" in po:
                            sd["vacuity"] = po["vacuity"]
                        np.savez_compressed(part_paths[p], **sd)
                ens_probas.append(outs["test"]["proba"])

                ev = evaluate_predictions(
                    classes, task,
                    outs["calibration"]["proba"], outs["calibration"]["logits"], y_ca_raw,
                    outs["validation"]["proba"], outs["validation"]["logits"], y_va_raw,
                    outs["test"]["proba"], outs["test"]["logits"], y_te_raw,
                    outs["unknown_holdout"]["proba"], outs["unknown_holdout"]["logits"],
                    vac_val=outs["validation"].get("vacuity"),
                    vac_te=outs["test"].get("vacuity"),
                    vac_unk=outs["unknown_holdout"].get("vacuity"),
                    ood_maha_val=maha_val, ood_maha_te=maha_te, seed=seed,
                )

                # Zero-shot UNSW transfer for binary models
                unsw_rec = None
                if task == "binary":
                    ou = predict_neural(model, X_unsw, batch_size=args.batch_size * 2, device=dev)
                    u_pred = ou["proba"].argmax(axis=1)
                    u_ent = predictive_entropy(ou["proba"])
                    u_msp = max_softmax_probability(ou["proba"])
                    u_corr = (u_pred == yb_unsw).astype(np.float64)
                    dg = DriftAwareGate.fit(
                        max_softmax_probability(outs["validation"]["proba"]),
                        (outs["validation"]["proba"].argmax(axis=1) == y_va).astype(np.float64),
                        maha_val, target_risk=0.01, ood_fpr=0.05,
                    )
                    dg_unsw = dg.evaluate(u_msp, maha_unsw, u_corr)
                    unsw_rec = {
                        "macro_f1": float(f1_score(yb_unsw, u_pred, average="macro")),
                        "mcc": float(matthews_corrcoef(yb_unsw, u_pred)),
                        "auroc": float(roc_auc_score(yb_unsw, ou["proba"][:, 1])),
                        "mean_entropy": float(u_ent.mean()),
                        "entropy_surge_vs_ton_test": float(u_ent.mean() / max(ev["test_mean_entropy"], 1e-12)),
                        "deferral_val_5pct_entropy": float((u_ent > ev["val_5pct_entropy_thr"]).mean()),
                        "drift_aware_gate_unsw": dg_unsw,
                    }
                    if "vacuity" in ou:
                        unsw_rec["mean_vacuity"] = float(ou["vacuity"].mean())
                        unsw_rec["vacuity_surge_vs_ton_test"] = float(
                            ou["vacuity"].mean() / max(float(outs["test"]["vacuity"].mean()), 1e-12)
                        )

                summary["models"].append({
                    "model": vname, "task": task, "seed": seed, "fit_sec": fit_sec,
                    "best_val_nll": meta["best_val_nll"], "eval": ev, "unsw_transfer": unsw_rec,
                })
                _flush()
                LOG.info("%s/%s/s%d DONE (%.0fs): MCC=%.4f MacroF1=%.4f ErrAUROC=%.4f HoldoutOOD=%.4f%s",
                         vname, task, seed, fit_sec,
                         ev["detection"]["mcc"], ev["detection"]["macro_f1"],
                         ev["error_detection"]["entropy"]["auroc"],
                         ev["heldout_ood"]["entropy"]["auroc"],
                         f" VacOOD={ev['heldout_ood']['evidential_vacuity']['auroc']:.4f}" if is_ev else "")

            if len(ens_probas) >= 2:
                ens = deep_ensemble_uncertainty(ens_probas)
                np.savez_compressed(pred_dir / f"ensemble_{ds_name}_{vname}_{task}_test.npz", **ens)

    # ------------------------------------------------------------------
    # Part B: Contrastive Flow-Text CLIP + LearnedPrototypeControl
    # ------------------------------------------------------------------
    text_fn = load_bge_cache(cfg.path("processed_dir") / "bge_small_attack_embeddings.npz")
    known_classes = sorted(np.unique(ym_tr_sub).astype(str).tolist())
    unknown_classes = sorted(cfg["unknown_attack"].get("held_out_classes", []))
    cls_idx_mc = {c: i for i, c in enumerate(known_classes)}
    y_tr_mc = np.array([cls_idx_mc[str(c)] for c in ym_tr_sub], dtype=np.int64)
    y_va_mc = np.array([cls_idx_mc[str(c)] for c in ym_all["validation"]], dtype=np.int64)
    emb_k = text_fn(get_descriptions(ds_name, known_classes, "technical_netflow"))
    emb_unsw = text_fn(get_descriptions("NF-UNSW-NB15-v2", UNSW_ALL, "technical_netflow"))

    fcfg = FlowTextConfig(
        d_token=args.d_token, n_heads=4, n_layers=args.n_layers, proj_dim=128, dropout=0.1,
        batch_size=args.batch_size, epochs=args.epochs, lr=1e-3, class_weight_mode="sqrt", device=str(dev),
    )
    for seed in args.seeds:
        for vname, is_ctrl in (("flow_text_clip", False), ("learned_proto_control", True)):
            if (vname, int(seed)) in done_ft:
                LOG.info("=== Skipping completed %s | seed=%d ===", vname, seed)
                continue
            ts = time.time()
            LOG.info("=== Training %s | seed=%d ===", vname, seed)
            model, meta = train_flow_text(
                X_tr_sub, y_tr_mc, Xt["validation"], y_va_mc, emb_k, fcfg,
                seed=seed, use_learned_prototypes=is_ctrl,
            )
            fit_sec = time.time() - ts
            ckpt = mdir / f"{ds_name}_{vname}_multiclass_seed{seed}.pt"
            torch.save({"state_dict": model.state_dict(), "known_classes": known_classes, "config": fcfg.__dict__}, ckpt)

            outs = {p: zero_shot_predict(model, Xt[p], emb_k, args.batch_size * 2, dev)
                    for p in ("calibration", "validation", "test", "unknown_holdout")}
            for p, po in outs.items():
                preds_lbl = np.array([known_classes[i] for i in po["proba"].argmax(axis=1)], dtype=str)
                np.savez_compressed(
                    pred_dir / f"pred_{ds_name}_{vname}_multiclass_seed{seed}_{p}.npz",
                    proba=po["proba"], logits=po["logits"], max_cosine=po["max_cosine"],
                    preds=preds_lbl, y_true=ym_all[p].astype(str), index=idx_all[p],
                )

            ev = evaluate_predictions(
                known_classes, "multiclass",
                outs["calibration"]["proba"], outs["calibration"]["logits"], ym_all["calibration"],
                outs["validation"]["proba"], outs["validation"]["logits"], ym_all["validation"],
                outs["test"]["proba"], outs["test"]["logits"], ym_all["test"],
                outs["unknown_holdout"]["proba"], outs["unknown_holdout"]["logits"],
                max_cos_val=outs["validation"]["max_cosine"],
                max_cos_te=outs["test"]["max_cosine"],
                max_cos_unk=outs["unknown_holdout"]["max_cosine"],
                ood_maha_val=maha_val, ood_maha_te=maha_te, seed=seed,
            )

            prompt_sens = None
            unsw_zs = None
            if not is_ctrl:
                prompt_sens = evaluate_prompt_sensitivity(
                    model, Xt["test"], ym_all["test"].astype(str),
                    Xt["unknown_holdout"], ym_all["unknown_holdout"].astype(str),
                    known_classes, unknown_classes, ds_name, text_fn, args.batch_size * 2, dev,
                )
                # Zero-shot UNSW-NB15 binary + 10-class naming via UNSW attack descriptions!
                ou = zero_shot_predict(model, X_unsw, emb_unsw, args.batch_size * 2, dev)
                u_preds_mc = np.array([UNSW_ALL[i] for i in ou["proba"].argmax(axis=1)], dtype=str)
                u_preds_bin = (u_preds_mc != "Benign").astype(np.int8)
                unsw_zs = {
                    "binary_macro_f1": float(f1_score(yb_unsw, u_preds_bin, average="macro")),
                    "binary_mcc": float(matthews_corrcoef(yb_unsw, u_preds_bin)),
                    "attack_recall": float(u_preds_bin[yb_unsw == 1].mean()),
                    "benign_recall": float((u_preds_bin[yb_unsw == 0] == 0).mean()),
                    "multiclass_macro_f1": float(f1_score(ym_unsw, u_preds_mc, average="macro", zero_division=0)),
                    "multiclass_weighted_f1": float(f1_score(ym_unsw, u_preds_mc, average="weighted", zero_division=0)),
                    "mean_max_cosine": float(ou["max_cosine"].mean()),
                }

            summary["flow_text"].append({
                "variant": vname, "seed": seed, "fit_sec": fit_sec,
                "best_val_nll": meta["best_val_nll"], "eval": ev,
                "prompt_sensitivity": prompt_sens, "unsw_zero_shot": unsw_zs,
            })
            _flush()
            LOG.info("%s/s%d DONE (%.0fs): MCC=%.4f MacroF1=%.4f CosOOD=%.4f%s",
                     vname, seed, fit_sec,
                     ev["detection"]["mcc"], ev["detection"]["macro_f1"],
                     ev["heldout_ood"]["neg_max_cosine"]["auroc"],
                     f" ZS_Recall={prompt_sens['zero_shot_recall_mean']:.4f}" if prompt_sens else "")

    summary["total_wall_sec"] = float(time.time() - t0)
    _flush()
    LOG.info("ALL OPTION 2 RUNS COMPLETE in %.1f min -> %s", summary["total_wall_sec"] / 60.0, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
