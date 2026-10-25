"""Phase 4 — detection metrics from STORED predictions.

Computes macro-F1, balanced accuracy, MCC, precision/recall, AUROC, AUPRC, and
confusion matrices. Reads only the saved ``.npz`` prediction files, so metrics
always correspond to persisted artefacts (no recomputation drift).
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config_loader import Config
from .utils import get_logger, write_json

LOG = get_logger("trust_def.evaluate")


def detection_metrics(
    y_true: np.ndarray,
    preds: np.ndarray,
    proba: np.ndarray,
    classes: list[str],
    task: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
    }
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, preds, labels=classes, zero_division=0
    )
    out["per_class"] = {
        c: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, c in enumerate(classes)
    }
    out["confusion_matrix"] = {
        "labels": classes,
        "matrix": confusion_matrix(y_true, preds, labels=classes).tolist(),
    }

    # AUROC / AUPRC
    try:
        if task == "binary":
            # positive class = attack (label "1")
            pos = classes.index("1") if "1" in classes else 1
            y_bin = (y_true == classes[pos]).astype(int)
            scores = proba[:, pos]
            out["auroc"] = float(roc_auc_score(y_bin, scores))
            out["auprc"] = float(average_precision_score(y_bin, scores))
        else:
            # one-vs-rest macro, restricted to classes present in y_true
            present = [c for c in classes if np.any(y_true == c)]
            y_oh = np.stack([(y_true == c).astype(int) for c in present], axis=1)
            cols = [classes.index(c) for c in present]
            out["auroc_macro_ovr"] = float(
                roc_auc_score(y_oh, proba[:, cols], average="macro", multi_class="ovr")
            )
            out["auprc_macro_ovr"] = float(
                average_precision_score(y_oh, proba[:, cols], average="macro")
            )
    except Exception as exc:
        out["auc_error"] = str(exc)
    return out


def _load_pred(npz_path: str) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def evaluate_file(npz_path: str, classes: list[str], task: str) -> dict[str, Any]:
    data = _load_pred(npz_path)
    return detection_metrics(data["y_true"], data["preds"], data["proba"], classes, task)


def run(config: Config, partition: str = "test") -> Path:
    """Evaluate every stored prediction file for the given partition."""
    from .utils import read_json

    manifest_path = config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json"
    results: dict[str, Any] = {"dataset": config["dataset"]["name"], "partition": partition, "models": []}

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        runs = manifest["runs"]
    else:
        # Fall back to globbing prediction files.
        runs = []
        pattern = str(config.path("predictions_dir") / f"pred_*_{partition}.npz")
        for f in sorted(glob.glob(pattern)):
            runs.append({"partitions": {partition: f}})

    for run_art in runs:
        if "error" in run_art:
            continue
        parts = run_art.get("partitions", {})
        if partition not in parts:
            continue
        classes = run_art.get("classes")
        task = run_art.get("task", "multiclass")
        if classes is None:
            data = _load_pred(parts[partition])
            classes = sorted(set(data["y_true"].tolist()) | set(data["preds"].tolist()))
        metrics = evaluate_file(parts[partition], classes, task)
        results["models"].append(
            {
                "model": run_art.get("model"),
                "task": task,
                "seed": run_art.get("seed"),
                "metrics": metrics,
            }
        )
        LOG.info(
            "%s/%s/seed%s macro_f1=%.4f mcc=%.4f",
            run_art.get("model"), task, run_art.get("seed"),
            metrics["macro_f1"], metrics["mcc"],
        )

    out = config.path("metrics_dir") / f"detection_{config['dataset']['name']}_{partition}.json"
    write_json(results, out)
    LOG.info("Detection metrics -> %s", out)
    return out
