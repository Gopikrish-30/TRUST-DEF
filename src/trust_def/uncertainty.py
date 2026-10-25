"""Phase 5 — predictive uncertainty and error ranking.

Scores: predictive entropy, maximum softmax probability (MSP), and margin
(top1 - top2). Evaluates whether these rank incorrect predictions above correct
ones (Experiment C): AUROC/AUPRC of error detection using each score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config_loader import Config
from .utils import get_logger, write_json

LOG = get_logger("trust_def.uncertainty")

_EPS = 1e-12


def predictive_entropy(proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, _EPS, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def max_softmax_probability(proba: np.ndarray) -> np.ndarray:
    return proba.max(axis=1)


def margin(proba: np.ndarray) -> np.ndarray:
    srt = np.sort(proba, axis=1)
    return srt[:, -1] - srt[:, -2]


def error_ranking(proba: np.ndarray, preds: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Can an uncertainty score identify errors? Higher score => more likely error.

    MSP and margin are *confidence*, so we negate them to align 'higher=error'.
    """
    is_error = (preds != y_true).astype(int)
    out: dict[str, Any] = {"n": int(len(y_true)), "error_rate": float(is_error.mean())}
    if is_error.sum() == 0 or is_error.sum() == len(is_error):
        out["note"] = "degenerate: all correct or all wrong; ranking metrics undefined"
        return out

    scores = {
        "entropy": predictive_entropy(proba),
        "neg_msp": -max_softmax_probability(proba),
        "neg_margin": -margin(proba),
    }
    out["error_detection"] = {}
    for name, s in scores.items():
        out["error_detection"][name] = {
            "auroc": float(roc_auc_score(is_error, s)),
            "auprc": float(average_precision_score(is_error, s)),
        }
    return out


def run(config: Config, partition: str = "test") -> Path:
    from .utils import read_json

    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json")
    results: dict[str, Any] = {"dataset": config["dataset"]["name"], "partition": partition, "models": []}

    for art in manifest["runs"]:
        if "error" in art or partition not in art.get("partitions", {}):
            continue
        with np.load(art["partitions"][partition], allow_pickle=False) as d:
            proba, preds, y_true = d["proba"], d["preds"], d["y_true"]
        res = error_ranking(proba, preds, y_true)
        res.update({"model": art["model"], "task": art["task"], "seed": art["seed"]})
        results["models"].append(res)
        if "error_detection" in res:
            LOG.info(
                "%s/%s/seed%s entropy-error AUROC=%.4f",
                art["model"], art["task"], art["seed"],
                res["error_detection"]["entropy"]["auroc"],
            )

    out = config.path("metrics_dir") / f"uncertainty_{config['dataset']['name']}_{partition}.json"
    write_json(results, out)
    LOG.info("Uncertainty metrics -> %s", out)
    return out
