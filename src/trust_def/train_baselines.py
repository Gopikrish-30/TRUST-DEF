"""Phase 4 — baseline classifiers.

Trains Logistic Regression, Random Forest, and LightGBM for both the binary and
multiclass tasks, across multiple seeds. For every (model, task, seed), the
calibration/validation/test/holdout probability vectors and predictions are
saved to ``outputs/predictions`` so all later analyses (calibration, uncertainty,
drift, trust policy) read stored artefacts rather than recomputing.

Hyperparameters come from the config; tuning is restricted to train/validation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config_loader import Config
from .datasets import DataBundle, load_bundle
from .preprocessing import fit_transform_train, load_pipeline, save_pipeline, transform
from .utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.train")

EVAL_PARTITIONS = ("calibration", "validation", "test", "unknown_holdout")


def _make_model(name: str, config: Config, task: str, seed: int):
    mcfg = config["models"][name]
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            max_iter=mcfg.get("max_iter", 2000),
            C=mcfg.get("C", 1.0),
            class_weight=mcfg.get("class_weight"),
            random_state=seed,
            n_jobs=mcfg.get("n_jobs", 1),
        )
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=mcfg.get("n_estimators", 300),
            max_depth=mcfg.get("max_depth"),
            max_samples=mcfg.get("max_samples"),
            class_weight=mcfg.get("class_weight"),
            n_jobs=mcfg.get("n_jobs", -1),
            random_state=seed,
        )
    if name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=mcfg.get("n_estimators", 500),
            learning_rate=mcfg.get("learning_rate", 0.05),
            num_leaves=mcfg.get("num_leaves", 64),
            class_weight=mcfg.get("class_weight"),
            n_jobs=mcfg.get("n_jobs", -1),
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def _targets(bundle: DataBundle, task: str, partition: str) -> np.ndarray:
    p = bundle[partition]
    return p.y_binary if task == "binary" else p.y_multiclass


def train_one(
    config: Config,
    bundle: DataBundle,
    Xt: dict[str, np.ndarray],
    name: str,
    task: str,
    seed: int,
) -> dict[str, Any]:
    set_global_seed(seed)
    pred_dir = config.path("predictions_dir")
    mdir = config.path("processed_dir") / "models"
    model_path = mdir / f"{config['dataset']['name']}_{name}_{task}_seed{seed}.joblib"
    part_files = {
        part: pred_dir / f"pred_{config['dataset']['name']}_{name}_{task}_seed{seed}_{part}.npz"
        for part in EVAL_PARTITIONS if part in bundle.partitions
    }
    if model_path.exists() and all(p.exists() for p in part_files.values()):
        try:
            with np.load(part_files["test"], allow_pickle=False) as d:
                if len(d["preds"]) == len(bundle["test"].index):
                    LOG.info("Reusing existing complete run: %s | task=%s | seed=%s", name, task, seed)
                    clf = joblib.load(model_path)
                    return {
                        "model": name,
                        "task": task,
                        "seed": seed,
                        "classes": [str(c) for c in clf.classes_],
                        "partitions": {part: str(p) for part, p in part_files.items()},
                        "model_path": str(model_path),
                    }
        except Exception:
            pass

    model = _make_model(name, config, task, seed)
    y_train = _targets(bundle, task, "train")
    LOG.info("fit %s | task=%s | seed=%s | n_train=%d", name, task, seed, len(y_train))
    model.fit(Xt["train"], y_train)
    classes = [str(c) for c in model.classes_]

    artefacts: dict[str, Any] = {
        "model": name,
        "task": task,
        "seed": seed,
        "classes": classes,
        "partitions": {},
    }
    for part in EVAL_PARTITIONS:
        if part not in bundle.partitions:
            continue
        # The unknown-attack holdout has no "known" multiclass target among the
        # trained classes; we still store probabilities for OOD scoring.
        proba = model.predict_proba(Xt[part])
        preds = model.predict(Xt[part])
        npz = pred_dir / f"pred_{config['dataset']['name']}_{name}_{task}_seed{seed}_{part}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        y_true = _targets(bundle, task, part)
        np.savez_compressed(
            npz,
            proba=proba.astype("float32"),
            preds=np.asarray(preds).astype(str),
            y_true=np.asarray(y_true).astype(str),
            index=bundle[part].index,
        )
        artefacts["partitions"][part] = str(npz)

    # Persist the fitted model for ablation/efficiency timing later.
    mdir = config.path("processed_dir") / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    model_path = mdir / f"{config['dataset']['name']}_{name}_{task}_seed{seed}.joblib"
    joblib.dump(model, model_path)
    artefacts["model_path"] = str(model_path)
    return artefacts


def run(config: Config) -> Path:
    bundle = load_bundle(config)

    # Fit preprocessing on train once; reuse for all models/tasks/seeds.
    pipe_path = config.path("processed_dir") / f"preprocessor_{config['dataset']['name']}.joblib"
    if pipe_path.exists():
        LOG.info("Reusing existing fitted preprocessor -> %s", pipe_path)
        pipe = load_pipeline(config)
        X_train_t = transform(config, pipe, bundle["train"].X)
    else:
        pipe, X_train_t = fit_transform_train(config, bundle["train"].X)
        save_pipeline(config, pipe)
    bundle.partitions["train"].X = None
    import gc
    gc.collect()

    Xt: dict[str, np.ndarray] = {"train": X_train_t}
    for part in EVAL_PARTITIONS:
        if part in bundle.partitions:
            Xt[part] = transform(config, pipe, bundle[part].X)
            bundle.partitions[part].X = None
            gc.collect()

    tasks = [t for t in ("binary", "multiclass") if config["tasks"].get(t)]
    enabled = [m for m in ("logreg", "random_forest", "lightgbm") if config["models"][m].get("enabled")]

    manifest: dict[str, Any] = {"dataset": config["dataset"]["name"], "runs": []}
    for task in tasks:
        for name in enabled:
            for seed in config.seeds:
                try:
                    art = train_one(config, bundle, Xt, name, task, seed)
                    manifest["runs"].append(art)
                except Exception as exc:  # keep going; record the failure
                    LOG.exception("training failed: %s/%s/seed%s", name, task, seed)
                    manifest["runs"].append(
                        {"model": name, "task": task, "seed": seed, "error": str(exc)}
                    )

    out = config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json"
    write_json(manifest, out)
    LOG.info("Training manifest -> %s (%d runs)", out, len(manifest["runs"]))
    return out
