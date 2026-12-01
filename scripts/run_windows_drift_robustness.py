"""Memory-safe Windows runner for Phase 6 (drift) and Phase 8 (robustness) on seed 42.

Reads NF-ToN-IoT-v2.csv in 1M-row float32 chunks (skipping unused columns) so
both stages run cleanly within an 8 GB RAM budget using the exact same
trust_def.drift and trust_def.robustness math and output schemas.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from trust_def.config_loader import Config
from trust_def.datasets import load_split_indices
from trust_def.drift import js_divergence, psi
from trust_def.io import downcast_numeric
from trust_def.preprocessing import load_pipeline
from trust_def.robustness import _metrics, _perturb
from trust_def.trust_score import fit_normalisers
from trust_def.utils import write_json

CONFIG_PATH = "configs/nf_ton_iot_v2.yaml"


def load_partition_arrays_float32(config: Config) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load only the 37 model features as overflow-safe float32 per partition + test y_binary."""
    t0 = time.perf_counter()
    splits = load_split_indices(config)
    features = config.model_features
    bin_col = config.binary_label_col
    n_feat = len(features)
    n_rows = 16940496

    part_names = ("train", "validation", "test", "unknown_holdout")
    # Map each CSV row index -> (part_id, local_pos)
    part_id_map = np.full(n_rows, -1, dtype=np.int8)
    local_pos_map = np.empty(n_rows, dtype=np.int32)
    arrays: dict[str, np.ndarray] = {}
    for pid, name in enumerate(part_names):
        idx = splits[name]
        arrays[name] = np.empty((len(idx), n_feat), dtype=np.float32)
        part_id_map[idx] = pid
        local_pos_map[idx] = np.arange(len(idx), dtype=np.int32)

    y_test_bin = np.empty(len(splits["test"]), dtype=np.int8)
    usecols = [*features, bin_col]

    offset = 0
    for chunk in pd.read_csv(config.raw_csv_path(), usecols=usecols, chunksize=1_000_000):
        m = len(chunk)
        chunk = downcast_numeric(chunk, float_dtype="float32")
        pids = part_id_map[offset : offset + m]
        lpos = local_pos_map[offset : offset + m]
        X_chunk = chunk[features].to_numpy(dtype=np.float32, copy=False)
        for pid, name in enumerate(part_names):
            mask = pids == pid
            if mask.any():
                arrays[name][lpos[mask]] = X_chunk[mask]
                if name == "test":
                    y_test_bin[lpos[mask]] = chunk[bin_col].to_numpy(dtype=np.int8, copy=False)[mask]
        offset += m

    del part_id_map, local_pos_map
    gc.collect()
    print(f"[Load float32] Loaded {offset:,} rows into 4 partitions in {time.perf_counter() - t0:.1f}s", flush=True)
    return arrays, y_test_bin


def run_drift(config: Config, arrays: dict[str, np.ndarray]) -> Path:
    t0 = time.perf_counter()
    features = config.model_features
    ref = arrays["train"]
    results: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "reference": "train",
        "comparisons": {},
    }
    for part in ("validation", "test", "unknown_holdout"):
        cur = arrays[part]
        per_feature: dict[str, dict[str, float]] = {}
        for j, f in enumerate(features):
            r = ref[:, j].astype(np.float64)
            c = cur[:, j].astype(np.float64)
            per_feature[f] = {"psi": psi(r, c, 10), "js": js_divergence(r, c, 10)}
        psis = np.array([v["psi"] for v in per_feature.values()])
        results["comparisons"][part] = {
            "per_feature": per_feature,
            "summary": {
                "mean_psi": float(psis.mean()),
                "max_psi": float(psis.max()),
                "features_psi_gt_0.1": int((psis > 0.1).sum()),
                "features_psi_gt_0.25": int((psis > 0.25).sum()),
            },
            "note": "Detects covariate shift only; not confirmed concept drift (needs labels).",
        }
        print(
            f"[Drift] train->{part}: mean_PSI={psis.mean():.4f} max_PSI={psis.max():.4f} (>0.25: {(psis > 0.25).sum()}/{len(features)})",
            flush=True,
        )

    out = config.path("metrics_dir") / f"drift_{config['dataset']['name']}.json"
    write_json(results, out)
    print(f"[Drift] Saved -> {out} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def run_robustness(config: Config, X_test: np.ndarray, y_test_bin: np.ndarray) -> Path:
    t0 = time.perf_counter()
    seed = config.primary_seed
    rng = np.random.default_rng(seed)
    features = config.model_features
    pipe = load_pipeline(config)

    model_path = (
        config.path("processed_dir") / "models"
        / f"{config['dataset']['name']}_random_forest_binary_seed{seed}.joblib"
    )
    clf = joblib.load(model_path)

    val_pred = config.path("predictions_dir") / f"pred_{config['dataset']['name']}_random_forest_binary_seed{seed}_validation.npz"
    with np.load(val_pred, allow_pickle=False) as d:
        norms = fit_normalisers(d["proba"])
    weights = config["trust"]["weighted_score"]

    X_raw = X_test.astype(np.float64)
    std = X_raw.std(axis=0)
    std[std == 0] = 1.0

    target_feats = config["preprocessing"].get("log1p_features", [])
    feat_idx = [features.index(f) for f in target_feats if f in features]
    grid = [
        {"kind": "gaussian_noise", "magnitudes": [0.0, 0.25, 0.5, 1.0, 2.0]},
        {"kind": "scaling", "magnitudes": [1.0, 1.5, 2.0, 5.0]},
        {"kind": "missing", "magnitudes": [1.0]},
        {"kind": "zeroing", "magnitudes": [1.0]},
    ]

    clean = _metrics(clf, pipe, config, X_raw, y_test_bin, norms, weights)
    print(f"[Robustness] Clean acc={clean['accuracy']:.4f}, entropy={clean['mean_entropy']:.4f}, trust={clean['mean_trust']:.4f}", flush=True)

    results: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "model": "random_forest",
        "task": "binary",
        "seed": seed,
        "target_features": target_feats,
        "clean": clean,
        "note": "Synthetic feature-level sensitivity probe, not a realistic packet attack.",
        "curves": {},
    }

    for spec in grid:
        kind = spec["kind"]
        curve = []
        for mag in spec["magnitudes"]:
            Xp = _perturb(X_raw, kind, mag, feat_idx, std, rng)
            m = _metrics(clf, pipe, config, Xp, y_test_bin, norms, weights)
            m["magnitude"] = mag
            m["accuracy_drop"] = clean["accuracy"] - m["accuracy"]
            m["trust_drop"] = clean["mean_trust"] - m["mean_trust"]
            curve.append(m)
            del Xp
            gc.collect()
        results["curves"][kind] = curve
        print(f"[Robustness] {kind}: acc {clean['accuracy']:.4f} -> {curve[-1]['accuracy']:.4f}, max trust_drop={max(c['trust_drop'] for c in curve):.4f}", flush=True)

    out = config.path("metrics_dir") / f"robustness_{config['dataset']['name']}_random_forest_binary.json"
    write_json(results, out)
    print(f"[Robustness] Saved -> {out} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def main() -> None:
    config = Config.load(CONFIG_PATH)
    arrays, y_test_bin = load_partition_arrays_float32(config)
    run_drift(config, arrays)
    X_test = arrays.pop("test")
    arrays.clear()
    gc.collect()
    run_robustness(config, X_test, y_test_bin)


if __name__ == "__main__":
    main()
