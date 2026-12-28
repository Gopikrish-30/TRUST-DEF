"""Batch C: Multi-Seed Neural Replication (seeds 13, 2024) + 3-Member Deep Ensemble.

Reuses saved `seed 42` checkpoints/predictions from Option 2 (`data/processed/models/`,
`outputs/predictions/`) and trains ONLY seeds `13` and `2024` for:
  * `ft_transformer` (binary & multiclass)
  * `flow_text_clip` (multiclass)

Then computes:
  1. 3-seed `mean ± std` (seeds 42, 13, 2024) for MCC, Macro-F1, ECE, Error AUROC,
     OOD Entropy AUROC, and CRC coverage/risk.
  2. Exact 3-member Deep Ensemble uncertainty decomposition (total entropy,
     aleatoric expected entropy, epistemic mutual information `MI = H(mean) - mean(H)`)
     on both in-distribution error detection and held-out `dos`/`injection` OOD!

Flushes incrementally to `outputs/metrics/batch_c_multiseed_neural_NF-ToN-IoT-v2.json`.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from trust_def.attack_descriptions import TEMPLATES, get_descriptions
from trust_def.calibration_ext import compute_calibration_metrics
from trust_def.config_loader import Config
from trust_def.conformal import apply_gate, conformal_risk_control_threshold, tie_aware_risk_coverage
from trust_def.datasets import load_bundle_arrays
from trust_def.flow_text_clip import FlowTextConfig, train_flow_text, zero_shot_predict
from trust_def.ood_baselines import evaluate_ood_separation
from trust_def.preprocessing import load_pipeline, transform
from trust_def.train_neural import (
    NeuralTrainConfig,
    deep_ensemble_uncertainty,
    predict_neural,
    select_device,
    train_ft_transformer,
)
from trust_def.uncertainty import max_softmax_probability, predictive_entropy
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.batch_c")

TON_ALL = ["Benign", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]


def _load_bge_cache(cache_path: Path):
    cached = dict(np.load(cache_path, allow_pickle=False))
    lookup: dict[str, np.ndarray] = {}
    for tpl in TEMPLATES:
        for c, vec in zip(TON_ALL, cached[f"ton_{tpl}"]):
            lookup[get_descriptions("NF-ToN-IoT-v2", [c], tpl)[0]] = vec

    def text_fn(ts: list[str]) -> np.ndarray:
        return np.stack([lookup[t] for t in ts], axis=0).astype(np.float32)

    return text_fn


def _rare_preserving_subsample(y_mc: np.ndarray, cap: int, seed: int, min_keep_all: int = 50_000) -> np.ndarray:
    if cap <= 0 or cap >= len(y_mc):
        return np.arange(len(y_mc), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_mc, return_counts=True)
    keep, large, used = [], [], 0
    for c, cnt in zip(classes, counts):
        idx = np.where(y_mc == c)[0]
        if cnt <= min_keep_all:
            keep.append(idx)
            used += len(idx)
        else:
            large.append(idx)
    rem = max(cap - used, 0)
    tot = sum(len(a) for a in large)
    for idx in large:
        take = max(1, min(len(idx), int(round(rem * len(idx) / tot))))
        keep.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(keep))


def _eval_probs(
    classes: list[str],
    p_cal: np.ndarray, y_cal_i: np.ndarray,
    p_val: np.ndarray,
    p_te: np.ndarray, y_te_i: np.ndarray,
    p_unk: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    pr_cal, pr_te = p_cal.argmax(1), p_te.argmax(1)
    c_cal = (pr_cal == y_cal_i).astype(np.float64)
    c_te = (pr_te == y_te_i).astype(np.float64)
    is_err = (1.0 - c_te).astype(int)
    ent_val = predictive_entropy(p_val)
    ent_te = predictive_entropy(p_te)
    ent_unk = predictive_entropy(p_unk)
    msp_cal = max_softmax_probability(p_cal)
    msp_te = max_softmax_probability(p_te)
    crc = conformal_risk_control_threshold(msp_cal, c_cal, alpha=0.01)
    crc_t = apply_gate(msp_te, c_te, crc["lambda_hat"])
    cal_m = compute_calibration_metrics(p_te, y_te_i)
    return {
        "seed": int(seed),
        "mcc": float(matthews_corrcoef(y_te_i, pr_te)),
        "macro_f1": float(f1_score(y_te_i, pr_te, average="macro", zero_division=0)),
        "error_rate": float(1.0 - c_te.mean()),
        "uncal_ece": float(cal_m["ece"]),
        "uncal_nll": float(cal_m["nll"]),
        "err_auroc_entropy": float(roc_auc_score(is_err, ent_te)),
        "err_auroc_1m_msp": float(roc_auc_score(is_err, 1.0 - msp_te)),
        "tie_aware_aurc_msp": tie_aware_risk_coverage(msp_te, c_te)["aurc"],
        "ood_entropy_auroc": float(evaluate_ood_separation(ent_te, ent_unk, ent_val)["auroc"]),
        "ood_1m_msp_auroc": float(evaluate_ood_separation(1.0 - msp_te, 1.0 - max_softmax_probability(p_unk), 1.0 - max_softmax_probability(p_val))["auroc"]),
        "crc_test_coverage": float(crc_t["coverage"]),
        "crc_test_risk": crc_t["risk"],
    }


def _save_preds(pred_dir: Path, ds: str, model: str, task: str, seed: int, split: str, proba: np.ndarray, y_true: np.ndarray, classes: list[str]):
    out = pred_dir / f"pred_{ds}_{model}_{task}_seed{seed}_{split}.npz"
    cls_arr = np.array(classes)
    preds = cls_arr[proba.argmax(1)]
    np.savez_compressed(out, proba=proba.astype(np.float32), preds=preds, y_true=y_true)


def _summarize_3seed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("mcc", "macro_f1", "error_rate", "uncal_ece", "uncal_nll", "err_auroc_entropy", "err_auroc_1m_msp", "tie_aware_aurc_msp", "ood_entropy_auroc", "crc_test_coverage")
    return {k: {"mean": float(np.mean([float(r[k]) for r in rows])), "std": float(np.std([float(r[k]) for r in rows]))} for k in keys}


def main() -> int:
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    ds_name = cfg["dataset"]["name"]
    device = select_device("auto")
    pred_dir = cfg.path("predictions_dir")
    model_dir = cfg._repo_root() / "data" / "processed" / "models"
    out_path = cfg.path("metrics_dir") / f"batch_c_multiseed_neural_{ds_name}.json"

    train_cap = 1_000_000
    epochs = 6
    batch_size = 8192
    seeds_all = (42, 13, 2024)
    seeds_new = (13, 2024)

    X_raw, yb, ym, _ = load_bundle_arrays(cfg)
    pipe = load_pipeline(cfg)
    Xt = {p: transform(cfg, pipe, X_raw[p]) for p in X_raw}
    del X_raw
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

    text_fn = _load_bge_cache(cfg._repo_root() / "data" / "processed" / "bge_small_attack_embeddings.npz")
    known_emb_np = text_fn(get_descriptions(ds_name, mc_classes, "technical_netflow"))

    results: dict[str, Any] = {
        "dataset": ds_name,
        "device": str(device),
        "train_cap": train_cap,
        "epochs": epochs,
        "seeds": list(seeds_all),
        "per_seed": {},
        "summary_3seed": {},
        "deep_ensemble_3member": {},
    }
    t0 = time.time()

    def _flush() -> None:
        results["elapsed_sec"] = float(time.time() - t0)
        write_json(results, out_path)

    # 1. FT-Transformer (binary & multiclass) for seeds 13 & 2024
    for task in ("binary", "multiclass"):
        classes = ["0", "1"] if task == "binary" else mc_classes
        yt_tr = yb_tr if task == "binary" else ym_tr
        yt_ca = yb_ca if task == "binary" else ym_ca
        yt_va = yb_va if task == "binary" else ym_va
        yt_te = yb_te if task == "binary" else ym_te
        y_ca_lbl = np.array(classes)[yt_ca]
        y_va_lbl = np.array(classes)[yt_va]
        y_te_lbl = np.array(classes)[yt_te]
        key = f"ft_transformer/{task}"

        for seed in seeds_new:
            p_chk = pred_dir / f"pred_{ds_name}_ft_transformer_{task}_seed{seed}_test.npz"
            if p_chk.exists():
                LOG.info("Skipping %s seed %d (cached)", key, seed)
                continue
            set_global_seed(seed)
            sub = _rare_preserving_subsample(ym["train"].astype(str), train_cap, seed=seed)
            ncfg = NeuralTrainConfig(
                d_token=64, n_heads=4, n_layers=2, dropout=0.1,
                evidential=False, loss="ce",
                batch_size=batch_size, epochs=epochs, lr=1e-3,
                class_weight_mode="sqrt", device=str(device),
            )
            LOG.info("Training %s seed=%d on %d rows (%d epochs, %s) ...", key, seed, len(sub), epochs, device)
            ts = time.time()
            model, hist = train_ft_transformer(
                Xt["train"][sub], yt_tr[sub],
                Xt["validation"], yt_va,
                n_classes=len(classes), cfg=ncfg, seed=seed,
            )
            torch.save({"state_dict": model.state_dict(), "classes": classes, "config": ncfg.__dict__},
                       model_dir / f"{ds_name}_ft_transformer_{task}_seed{seed}.pt")
            for sp in ("calibration", "validation", "test", "unknown_holdout"):
                out_p = predict_neural(model, Xt[sp], batch_size=batch_size * 2, device=device)
                y_sp = {"calibration": y_ca_lbl, "validation": y_va_lbl, "test": y_te_lbl, "unknown_holdout": ym["unknown_holdout"].astype(str)}[sp]
                _save_preds(pred_dir, ds_name, "ft_transformer", task, seed, sp, out_p["proba"], y_sp, classes)
            LOG.info("  DONE %s seed=%d in %.0fs (best_val_nll=%.4f)", key, seed, time.time() - ts, hist["best_val_nll"])
            del model
            gc.collect()

        per_seed_rows, ens_cal, ens_val, ens_te, ens_unk = [], [], [], [], []
        for seed in seeds_all:
            p_ca = np.load(pred_dir / f"pred_{ds_name}_ft_transformer_{task}_seed{seed}_calibration.npz", allow_pickle=False)["proba"]
            p_va = np.load(pred_dir / f"pred_{ds_name}_ft_transformer_{task}_seed{seed}_validation.npz", allow_pickle=False)["proba"]
            p_te = np.load(pred_dir / f"pred_{ds_name}_ft_transformer_{task}_seed{seed}_test.npz", allow_pickle=False)["proba"]
            p_un = np.load(pred_dir / f"pred_{ds_name}_ft_transformer_{task}_seed{seed}_unknown_holdout.npz", allow_pickle=False)["proba"]
            per_seed_rows.append(_eval_probs(classes, p_ca, yt_ca, p_va, p_te, yt_te, p_un, seed=seed))
            ens_cal.append(p_ca)
            ens_val.append(p_va)
            ens_te.append(p_te)
            ens_unk.append(p_un)

        results["per_seed"][key] = per_seed_rows
        results["summary_3seed"][key] = _summarize_3seed(per_seed_rows)

        d_va = deep_ensemble_uncertainty(ens_val)
        d_te = deep_ensemble_uncertainty(ens_te)
        d_un = deep_ensemble_uncertainty(ens_unk)
        p_ens_ca = np.mean(ens_cal, axis=0)
        p_ens_te = d_te["proba_mean"]
        is_err = (p_ens_te.argmax(1) != yt_te).astype(int)
        results["deep_ensemble_3member"][key] = {
            **_eval_probs(classes, p_ens_ca, yt_ca, d_va["proba_mean"], p_ens_te, yt_te, d_un["proba_mean"], seed=-1),
            "err_auroc_epistemic_mi": float(roc_auc_score(is_err, d_te["epistemic_mi"])),
            "err_auroc_aleatoric": float(roc_auc_score(is_err, d_te["aleatoric_entropy"])),
            "ood_epistemic_mi_auroc": float(evaluate_ood_separation(d_te["epistemic_mi"], d_un["epistemic_mi"], d_va["epistemic_mi"])["auroc"]),
            "ood_aleatoric_auroc": float(evaluate_ood_separation(d_te["aleatoric_entropy"], d_un["aleatoric_entropy"], d_va["aleatoric_entropy"])["auroc"]),
        }
        LOG.info("  3-Seed %s: MCC=%.4f±%.4f | Ensemble MCC=%.4f OOD(tot)=%.4f OOD(MI)=%.4f",
                 key,
                 results["summary_3seed"][key]["mcc"]["mean"],
                 results["summary_3seed"][key]["mcc"]["std"],
                 results["deep_ensemble_3member"][key]["mcc"],
                 results["deep_ensemble_3member"][key]["ood_entropy_auroc"],
                 results["deep_ensemble_3member"][key]["ood_epistemic_mi_auroc"])
        _flush()

    # 2. Flow-Text CLIP (multiclass) for seeds 13 & 2024
    key = "flow_text_clip/multiclass"
    y_ca_lbl = np.array(mc_classes)[ym_ca]
    y_va_lbl = np.array(mc_classes)[ym_va]
    y_te_lbl = np.array(mc_classes)[ym_te]
    for seed in seeds_new:
        p_chk = pred_dir / f"pred_{ds_name}_flow_text_clip_multiclass_seed{seed}_test.npz"
        if p_chk.exists():
            LOG.info("Skipping %s seed %d (cached)", key, seed)
            continue
        set_global_seed(seed)
        sub = _rare_preserving_subsample(ym["train"].astype(str), train_cap, seed=seed)
        ft_cfg = FlowTextConfig(
            d_token=64, n_heads=4, n_layers=2, proj_dim=128, dropout=0.1,
            batch_size=batch_size, epochs=epochs, lr=1e-3,
            class_weight_mode="sqrt", device=str(device),
        )
        LOG.info("Training %s seed=%d on %d rows (%d epochs, %s) ...", key, seed, len(sub), epochs, device)
        ts = time.time()
        model, hist = train_flow_text(
            Xt["train"][sub], ym_tr[sub],
            Xt["validation"], ym_va,
            text_emb_known=known_emb_np, cfg=ft_cfg,
            seed=seed, use_learned_prototypes=False,
        )
        torch.save({"state_dict": model.state_dict(), "known_classes": mc_classes, "config": ft_cfg.__dict__},
                   model_dir / f"{ds_name}_flow_text_clip_multiclass_seed{seed}.pt")
        for sp in ("calibration", "validation", "test", "unknown_holdout"):
            out_p = zero_shot_predict(model, Xt[sp], known_emb_np, batch_size=batch_size * 2, device=device)
            y_sp = {"calibration": y_ca_lbl, "validation": y_va_lbl, "test": y_te_lbl, "unknown_holdout": ym["unknown_holdout"].astype(str)}[sp]
            _save_preds(pred_dir, ds_name, "flow_text_clip", "multiclass", seed, sp, out_p["proba"], y_sp, mc_classes)
        LOG.info("  DONE %s seed=%d in %.0fs (best_val_nll=%.4f)", key, seed, time.time() - ts, hist["best_val_nll"])
        del model
        gc.collect()

    per_seed_rows, ens_cal, ens_val, ens_te, ens_unk = [], [], [], [], []
    for seed in seeds_all:
        p_ca = np.load(pred_dir / f"pred_{ds_name}_flow_text_clip_multiclass_seed{seed}_calibration.npz", allow_pickle=False)["proba"]
        p_va = np.load(pred_dir / f"pred_{ds_name}_flow_text_clip_multiclass_seed{seed}_validation.npz", allow_pickle=False)["proba"]
        p_te = np.load(pred_dir / f"pred_{ds_name}_flow_text_clip_multiclass_seed{seed}_test.npz", allow_pickle=False)["proba"]
        p_un = np.load(pred_dir / f"pred_{ds_name}_flow_text_clip_multiclass_seed{seed}_unknown_holdout.npz", allow_pickle=False)["proba"]
        per_seed_rows.append(_eval_probs(mc_classes, p_ca, ym_ca, p_va, p_te, ym_te, p_un, seed=seed))
        ens_cal.append(p_ca)
        ens_val.append(p_va)
        ens_te.append(p_te)
        ens_unk.append(p_un)

    results["per_seed"][key] = per_seed_rows
    results["summary_3seed"][key] = _summarize_3seed(per_seed_rows)
    d_va = deep_ensemble_uncertainty(ens_val)
    d_te = deep_ensemble_uncertainty(ens_te)
    d_un = deep_ensemble_uncertainty(ens_unk)
    is_err = (d_te["proba_mean"].argmax(1) != ym_te).astype(int)
    results["deep_ensemble_3member"][key] = {
        **_eval_probs(mc_classes, np.mean(ens_cal, axis=0), ym_ca, d_va["proba_mean"], d_te["proba_mean"], ym_te, d_un["proba_mean"], seed=-1),
        "err_auroc_epistemic_mi": float(roc_auc_score(is_err, d_te["epistemic_mi"])),
        "err_auroc_aleatoric": float(roc_auc_score(is_err, d_te["aleatoric_entropy"])),
        "ood_epistemic_mi_auroc": float(evaluate_ood_separation(d_te["epistemic_mi"], d_un["epistemic_mi"], d_va["epistemic_mi"])["auroc"]),
        "ood_aleatoric_auroc": float(evaluate_ood_separation(d_te["aleatoric_entropy"], d_un["aleatoric_entropy"], d_va["aleatoric_entropy"])["auroc"]),
    }
    _flush()
    LOG.info("Batch C complete in %.1f min -> %s", (time.time() - t0) / 60.0, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
