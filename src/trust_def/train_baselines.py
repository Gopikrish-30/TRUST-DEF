"""Phase 4 — baseline classifiers with provenance-verified artifact reuse.

Trains Logistic Regression, Random Forest, and LightGBM for binary and
multiclass tasks across configured seeds. For every (model, task, seed), raw
prediction probabilities, labels, and row indices are stored in
``outputs/predictions/``, while fitted models and immutable provenance sidecars
are stored in ``data/processed/models/``.

Existing model/prediction artifacts are reused ONLY when all critical
provenance hashes match (config hash, feature schema hash, split manifest hash,
dataset identifier, seed, model family, task, and hyperparameters) and stored
partition indices match the active bundle identically.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import psutil

from .config_loader import Config
from .datasets import DataBundle, load_bundle
from .io import file_size_bytes, sha256_file
from .preprocessing import fit_transform_train, load_pipeline, save_pipeline, transform
from .utils import get_logger, git_commit, library_versions, read_json, set_global_seed, write_json

LOG = get_logger("trust_def.train")

EVAL_PARTITIONS = ("calibration", "validation", "test", "unknown_holdout")


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_config_hash(config: Config, model_name: str | None = None) -> str:
    payload: dict[str, Any] = {
        "dataset": config["dataset"],
        "schema": config["schema"],
        "preprocessing": config["preprocessing"],
        "split": config["split"],
        "unknown_attack": config["unknown_attack"],
        "tasks": config["tasks"],
    }
    if model_name is not None:
        payload["model_config"] = config["models"][model_name]
    else:
        payload["models"] = config["models"]
    return _canonical_sha256(payload)


def compute_feature_schema_hash(config: Config) -> str:
    return _canonical_sha256({
        "model_features": config.model_features,
        "dropped_identifiers": config.identifier_features,
        "dropped_leakage": config.leakage_features,
        "log1p_features": config["preprocessing"].get("log1p_features", []),
        "scaler": config["preprocessing"].get("scaler"),
        "float_dtype": config["preprocessing"].get("float_dtype", "float32"),
    })


def compute_split_manifest_hash(config: Config) -> str | None:
    npz_path = config.path("manifests_dir") / f"splits_{config['dataset']['name']}.npz"
    if npz_path.exists():
        return sha256_file(npz_path)
    return None


def compute_dataset_identifier(config: Config) -> dict[str, Any]:
    csv_path = config.raw_csv_path()
    ident: dict[str, Any] = {"dataset": config["dataset"]["name"], "raw_csv": str(csv_path)}
    if not csv_path.exists():
        return ident
    fsize = file_size_bytes(csv_path)
    ident["size_bytes"] = fsize
    # Check existing audit report first for large datasets (> 50 MB) if size matches
    audit_path = config.path("manifests_dir") / f"audit_{config['dataset']['name']}.json"
    if fsize > 50_000_000 and audit_path.exists():
        try:
            rep = read_json(audit_path)
            finfo = rep.get("file", {})
            if finfo.get("size_bytes") == fsize and finfo.get("sha256"):
                ident["sha256"] = finfo["sha256"]
                ident["sha256_source"] = str(audit_path)
                return ident
        except Exception:
            pass
    ident["sha256"] = sha256_file(csv_path)
    ident["sha256_source"] = "computed"
    return ident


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


def build_run_provenance(
    config: Config,
    name: str,
    task: str,
    seed: int,
    hyperparameters: dict[str, Any],
    model_path: Path,
    part_files: dict[str, Path],
    dataset_ident: dict[str, Any] | None = None,
    split_hash: str | None = None,
) -> dict[str, Any]:
    ds_id = dataset_ident if dataset_ident is not None else compute_dataset_identifier(config)
    sp_hash = split_hash if split_hash is not None else compute_split_manifest_hash(config)
    return {
        "schema_version": 2,
        "git_commit": git_commit(),
        "config_hash": compute_config_hash(config, model_name=name),
        "dataset_identifier": {
            "dataset": ds_id.get("dataset"),
            "size_bytes": ds_id.get("size_bytes"),
            "sha256": ds_id.get("sha256"),
        },
        "split_manifest_hash": sp_hash,
        "feature_schema_hash": compute_feature_schema_hash(config),
        "seed": int(seed),
        "model": name,
        "task": task,
        "hyperparameters": hyperparameters,
        "training_parameters": {
            "float_dtype": config["preprocessing"].get("float_dtype", "float32"),
            "n_model_features": len(config.model_features),
            "held_out_classes": sorted(config["unknown_attack"].get("held_out_classes", [])),
        },
        "library_versions": library_versions(),
        "python_version": sys.version.split()[0],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": {
            "split_strategy": config["split"]["strategy"],
            "calibration_partition": "calibration",
            "threshold_partition": "validation",
            "test_partition": "test",
            "unknown_holdout_partition": "unknown_holdout",
        },
        "artifact_paths": {
            "model_path": str(model_path),
            "partitions": {part: str(p) for part, p in part_files.items()},
        },
        "reproducibility_note": (
            "RandomForest/LogisticRegression/LightGBM are seeded via numpy/sklearn/lightgbm "
            "random_state; multi-threaded floating-point reductions can vary slightly across OS/CPU BLAS builds."
        ),
    }


def _provenance_matches(saved: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, str]:
    for key in ("config_hash", "split_manifest_hash", "feature_schema_hash", "seed", "model", "task"):
        if saved.get(key) != expected.get(key):
            return False, f"mismatch in {key}: {saved.get(key)!r} != {expected.get(key)!r}"
    if saved.get("hyperparameters") != expected.get("hyperparameters"):
        return False, "mismatch in hyperparameters"
    saved_ds = saved.get("dataset_identifier", {})
    exp_ds = expected.get("dataset_identifier", {})
    if saved_ds.get("sha256") != exp_ds.get("sha256") or saved_ds.get("size_bytes") != exp_ds.get("size_bytes"):
        return False, "mismatch in dataset_identifier"
    return True, "ok"


def _archive_stale_artifacts(paths: list[Path], stamp: str) -> None:
    for p in paths:
        if p.exists():
            backup = p.with_name(f"{p.name}.stale_{stamp}")
            if not backup.exists():
                p.replace(backup)


def train_one(
    config: Config,
    bundle: DataBundle,
    Xt: dict[str, np.ndarray],
    name: str,
    task: str,
    seed: int,
    dataset_ident: dict[str, Any] | None = None,
    split_hash: str | None = None,
) -> dict[str, Any]:
    set_global_seed(seed)
    pred_dir = config.path("predictions_dir")
    mdir = config.path("processed_dir") / "models"
    model_path = mdir / f"{config['dataset']['name']}_{name}_{task}_seed{seed}.joblib"
    prov_path = mdir / f"{config['dataset']['name']}_{name}_{task}_seed{seed}.provenance.json"
    part_files = {
        part: pred_dir / f"pred_{config['dataset']['name']}_{name}_{task}_seed{seed}_{part}.npz"
        for part in EVAL_PARTITIONS if part in bundle.partitions
    }

    expected_prov = build_run_provenance(
        config=config,
        name=name,
        task=task,
        seed=seed,
        hyperparameters=dict(config["models"][name]),
        model_path=model_path,
        part_files=part_files,
        dataset_ident=dataset_ident,
        split_hash=split_hash,
    )

    artifacts_exist = model_path.exists() and prov_path.exists() and all(p.exists() for p in part_files.values())
    if artifacts_exist:
        try:
            saved_prov = read_json(prov_path)
            ok, reason = _provenance_matches(saved_prov, expected_prov)
            if not ok:
                LOG.warning("Stale artifact invalidated (%s/%s/seed%s): %s", name, task, seed, reason)
            else:
                indices_ok = True
                for part, p in part_files.items():
                    with np.load(p, allow_pickle=False) as d:
                        if not np.array_equal(d["index"], bundle[part].index) or len(d["preds"]) != len(bundle[part].index):
                            indices_ok = False
                            break
                if indices_ok:
                    clf = joblib.load(model_path)
                    LOG.info("Reusing provenance-verified run: %s | task=%s | seed=%s", name, task, seed)
                    return {
                        "model": name,
                        "task": task,
                        "seed": seed,
                        "classes": [str(c) for c in clf.classes_],
                        "partitions": {part: str(p) for part, p in part_files.items()},
                        "model_path": str(model_path),
                        "provenance_path": str(prov_path),
                        "provenance": saved_prov,
                        "resource_metrics": saved_prov.get("resource_metrics", {}),
                    }
                LOG.warning("Partition index mismatch on cached run (%s/%s/seed%s); retraining.", name, task, seed)
        except Exception as exc:
            LOG.warning("Artifact verification failed (%s/%s/seed%s): %s; retraining.", name, task, seed, exc)
    elif model_path.exists() or any(p.exists() for p in part_files.values()):
        LOG.warning("Missing provenance or incomplete artifacts for %s/%s/seed%s; retraining without unsafe reuse.", name, task, seed)

    # Archive stale/unverified files rather than silently overwriting them
    if model_path.exists() or prov_path.exists() or any(p.exists() for p in part_files.values()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        _archive_stale_artifacts([model_path, prov_path, *part_files.values()], stamp)

    proc = psutil.Process(os.getpid())
    rss_before_mb = round(proc.memory_info().rss / (1024 ** 2), 2)
    t0 = time.perf_counter()

    model = _make_model(name, config, task, seed)
    y_train = _targets(bundle, task, "train")
    LOG.info("fit %s | task=%s | seed=%s | n_train=%d", name, task, seed, len(y_train))
    model.fit(Xt["train"], y_train)
    fit_s = time.perf_counter() - t0
    mi_fit = proc.memory_info()
    rss_after_fit_mb = round(mi_fit.rss / (1024 ** 2), 2)
    peak_wset_mb = round(getattr(mi_fit, "peak_wset", mi_fit.rss) / (1024 ** 2), 2)

    cls_arr = np.asarray(model.classes_)
    classes = [str(c) for c in cls_arr]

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
        proba = model.predict_proba(Xt[part])
        preds = cls_arr[np.argmax(proba, axis=1)]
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
        del proba, preds

    total_s = time.perf_counter() - t0
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    del model
    gc.collect()
    rss_after_gc_mb = round(proc.memory_info().rss / (1024 ** 2), 2)

    resource_metrics = {
        "fit_runtime_s": round(fit_s, 3),
        "total_runtime_s": round(total_s, 3),
        "rss_before_mb": rss_before_mb,
        "rss_after_fit_mb": rss_after_fit_mb,
        "rss_after_gc_mb": rss_after_gc_mb,
        "peak_wset_mb": peak_wset_mb,
    }
    expected_prov["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    expected_prov["resource_metrics"] = resource_metrics
    write_json(expected_prov, prov_path)
    artefacts["model_path"] = str(model_path)
    artefacts["provenance_path"] = str(prov_path)
    artefacts["provenance"] = expected_prov
    artefacts["resource_metrics"] = resource_metrics
    LOG.info(
        "done %s/%s/seed%s fit=%.1fs total=%.1fs peak_wset=%.0fMB",
        name, task, seed, fit_s, total_s, peak_wset_mb,
    )
    return artefacts


def run(config: Config) -> Path:
    bundle = load_bundle(config)
    dataset_ident = compute_dataset_identifier(config)
    split_hash = compute_split_manifest_hash(config)
    schema_hash = compute_feature_schema_hash(config)
    pre_cfg_hash = compute_config_hash(config, model_name=None)

    pdir = config.path("processed_dir")
    pipe_path = pdir / f"preprocessor_{config['dataset']['name']}.joblib"
    pipe_prov_path = pdir / f"preprocessor_{config['dataset']['name']}.provenance.json"
    expected_pipe_prov = {
        "split_manifest_hash": split_hash,
        "feature_schema_hash": schema_hash,
        "dataset_identifier": {
            "dataset": dataset_ident.get("dataset"),
            "size_bytes": dataset_ident.get("size_bytes"),
            "sha256": dataset_ident.get("sha256"),
        },
        "preprocessing": config["preprocessing"],
        "config_hash": pre_cfg_hash,
    }

    reuse_pipe = False
    if pipe_path.exists() and pipe_prov_path.exists():
        try:
            sp = read_json(pipe_prov_path)
            if (
                sp.get("split_manifest_hash") == split_hash
                and sp.get("feature_schema_hash") == schema_hash
                and sp.get("dataset_identifier") == expected_pipe_prov["dataset_identifier"]
                and sp.get("preprocessing") == expected_pipe_prov["preprocessing"]
            ):
                reuse_pipe = True
        except Exception:
            reuse_pipe = False

    if reuse_pipe:
        LOG.info("Reusing provenance-verified preprocessor -> %s", pipe_path)
        pipe = load_pipeline(config)
        X_train_t = transform(config, pipe, bundle["train"].X)
    else:
        pipe, X_train_t = fit_transform_train(config, bundle["train"].X)
        save_pipeline(config, pipe)
        write_json(expected_pipe_prov, pipe_prov_path)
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

    manifest: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "dataset_identifier": dataset_ident,
        "split_manifest_hash": split_hash,
        "feature_schema_hash": schema_hash,
        "runs": [],
    }
    out = config.path("metrics_dir") / f"train_manifest_{config['dataset']['name']}.json"
    for task in tasks:
        for name in enabled:
            for seed in config.seeds:
                try:
                    art = train_one(
                        config, bundle, Xt, name, task, seed,
                        dataset_ident=dataset_ident, split_hash=split_hash,
                    )
                    manifest["runs"].append(art)
                except Exception as exc:
                    LOG.exception("training failed: %s/%s/seed%s", name, task, seed)
                    manifest["runs"].append(
                        {"model": name, "task": task, "seed": seed, "error": str(exc)}
                    )
                write_json(manifest, out)

    LOG.info("Training manifest -> %s (%d runs)", out, len(manifest["runs"]))
    return out
