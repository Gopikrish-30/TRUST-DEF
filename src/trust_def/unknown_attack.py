"""Phase 6 — unknown-attack (open-set) evaluation.

The held-out attack classes (config: unknown_attack.held_out_classes) were kept
out of training entirely. Here we ask: can a confidence/uncertainty-derived OOD
score separate KNOWN test flows from the UNKNOWN held-out flows?

Score = predictive uncertainty (entropy) or 1 - MSP. We report AUROC/AUPRC for
known-vs-unknown separation, plus unknown recall at a validation-chosen
threshold and the benign false-positive rate.

Important (research-plan 9.3): this measures detection of a flow as
*unknown/suspicious*, NOT correct naming of its attack family.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config_loader import Config
from .uncertainty import max_softmax_probability, predictive_entropy
from .utils import get_logger, write_json

LOG = get_logger("trust_def.unknown_attack")


def _ood_scores(proba: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "entropy": predictive_entropy(proba),
        "one_minus_msp": 1.0 - max_softmax_probability(proba),
    }


def known_vs_unknown(
    proba_known: np.ndarray,
    proba_unknown: np.ndarray,
    proba_val_known: np.ndarray,
    target_fpr: float = 0.05,
) -> dict[str, Any]:
    """OOD separation of known (label 0) vs unknown (label 1).

    Threshold is chosen on the VALIDATION known scores to hit a target false
    positive rate, then applied to the test known + unknown sets.
    """
    out: dict[str, Any] = {}
    sk = _ood_scores(proba_known)
    su = _ood_scores(proba_unknown)
    svk = _ood_scores(proba_val_known)

    for name in sk:
        scores = np.concatenate([sk[name], su[name]])
        labels = np.concatenate([np.zeros(len(sk[name])), np.ones(len(su[name]))])
        auroc = float(roc_auc_score(labels, scores))
        auprc = float(average_precision_score(labels, scores))

        # threshold at target FPR using validation known scores
        thr = float(np.quantile(svk[name], 1.0 - target_fpr))
        unknown_recall = float((su[name] > thr).mean())
        known_fpr = float((sk[name] > thr).mean())
        out[name] = {
            "auroc": auroc,
            "auprc": auprc,
            "threshold_at_val_fpr": thr,
            "target_fpr": target_fpr,
            "unknown_recall": unknown_recall,
            "known_false_positive_rate": known_fpr,
        }
    return out


def run(config: Config) -> Path:
    from .utils import read_json

    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json")
    results: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "held_out_classes": config["unknown_attack"].get("held_out_classes", []),
        "note": "Detection as unknown/suspicious, not attack-family naming.",
        "models": [],
    }

    for art in manifest["runs"]:
        if "error" in art:
            continue
        parts = art.get("partitions", {})
        if "unknown_holdout" not in parts or "test" not in parts or "validation" not in parts:
            continue
        with np.load(parts["test"], allow_pickle=False) as d:
            proba_known = d["proba"]
        with np.load(parts["unknown_holdout"], allow_pickle=False) as d:
            proba_unknown = d["proba"]
        with np.load(parts["validation"], allow_pickle=False) as d:
            proba_val = d["proba"]
        res = known_vs_unknown(proba_known, proba_unknown, proba_val)
        res = {"model": art["model"], "task": art["task"], "seed": art["seed"], "scores": res}
        results["models"].append(res)
        LOG.info(
            "%s/%s/seed%s unknown AUROC(entropy)=%.4f",
            art["model"], art["task"], art["seed"],
            res["scores"]["entropy"]["auroc"],
        )

    out = config.path("metrics_dir") / f"unknown_attack_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Unknown-attack metrics -> %s", out)
    return out
