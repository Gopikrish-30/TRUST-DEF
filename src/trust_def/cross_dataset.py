"""Phase 9 — cross-dataset generalisation.

Applies a model + preprocessor trained on the primary dataset (NF-ToN-IoT-v2) to a
TARGET dataset in the same NetFlow v2 family (NF-UNSW-NB15-v2 /
NF-CSE-CIC-IDS2018-v2). Because the 43-feature schema is identical by construction,
no ad-hoc feature mapping is needed — but we still enforce a hard schema guard and
harmonise labels before scoring.

Honesty policy (research-plan §8 Phase 9): failed transfer is reported as a result,
not hidden. Only the BINARY task transfers cleanly across datasets (attack families
differ); multiclass transfer is reported only for label-compatible classes if any.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config_loader import Config
from .evaluation import detection_metrics
from .io import read_csv
from .preprocessing import load_pipeline
from .uncertainty import predictive_entropy
from .utils import get_logger, write_json

LOG = get_logger("trust_def.cross_dataset")


class SchemaMismatchError(RuntimeError):
    pass


def assert_schema_compatible(source: Config, target_cfg: dict[str, Any], target_cols: list[str]) -> None:
    """Hard guard: target must contain every source model feature + binary label."""
    need = set(source.model_features) | {source.binary_label_col}
    have = set(target_cols)
    missing = sorted(need - have)
    if missing:
        raise SchemaMismatchError(
            f"Target dataset missing required columns {missing}. Cross-dataset "
            "transfer is only valid on the identical NF-v2 43-feature schema."
        )


def run(
    config: Config,
    target_config_path: str,
    model: str = "random_forest",
    task: str = "binary",
) -> Path:
    source = config
    target = Config.load(target_config_path)
    seed = source.primary_seed

    model_path = (
        source.path("processed_dir") / "models"
        / f"{source['dataset']['name']}_{model}_{task}_seed{seed}.joblib"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Source model not found: {model_path}. Train on source first.")
    clf = joblib.load(model_path)
    pipe = load_pipeline(source)  # preprocessor fitted on SOURCE train only

    # Load the target (optionally subsampled via its own config).
    usecols = list({*source.model_features, target.binary_label_col, target.multiclass_label_col})
    target_csv = target.raw_csv_path()
    if not target_csv.exists():
        raise FileNotFoundError(
            f"Target CSV not found: {target_csv}. Download the target NF-v2 dataset first."
        )
    # Peek header for the schema guard.
    header = read_csv(target_csv, nrows=1).columns.tolist()
    assert_schema_compatible(source, target.raw, header)

    nsub = target["split"].get("dev_subsample_rows")
    df = read_csv(target_csv, usecols=usecols, nrows=nsub)

    X = df[source.model_features].to_numpy(dtype="float64")
    Xt = np.nan_to_num(pipe.transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")

    classes = [str(c) for c in clf.classes_]
    proba = clf.predict_proba(Xt)
    preds = clf.predict(Xt).astype(str)

    results: dict[str, Any] = {
        "source": source["dataset"]["name"],
        "target": target["dataset"]["name"],
        "model": model, "task": task, "seed": seed,
        "n_target": int(len(df)),
        "note": "Binary transfer on identical NF-v2 schema; preprocessor fit on SOURCE only.",
    }

    if task == "binary":
        y_true = df[target.binary_label_col].to_numpy().astype(str)
        results["metrics"] = detection_metrics(y_true, preds, proba, classes, "binary")
        results["mean_entropy"] = float(predictive_entropy(proba).mean())
        LOG.info(
            "transfer %s -> %s: macro_f1=%.4f mcc=%.4f",
            results["source"], results["target"],
            results["metrics"]["macro_f1"], results["metrics"]["mcc"],
        )
    else:
        # Multiclass: only score on classes the source model knows AND target has.
        y_true = df[target.multiclass_label_col].to_numpy().astype(str)
        shared = sorted(set(classes) & set(np.unique(y_true)))
        results["shared_classes"] = shared
        if shared:
            mask = np.isin(y_true, shared)
            results["metrics_shared_only"] = detection_metrics(
                y_true[mask], preds[mask], proba[mask], classes, "multiclass"
            )
        results["warning"] = (
            "Attack taxonomies differ across datasets; multiclass transfer is only "
            "meaningful for shared class names and is reported as such."
        )
        LOG.info("multiclass transfer shared classes: %s", shared)

    out = source.path("metrics_dir") / (
        f"cross_dataset_{source['dataset']['name']}_to_{target['dataset']['name']}_{model}_{task}.json"
    )
    write_json(results, out)
    LOG.info("Cross-dataset metrics -> %s", out)
    return out
