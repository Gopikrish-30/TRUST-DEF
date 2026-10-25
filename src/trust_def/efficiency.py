"""Phase 10 — efficiency and overhead measurement.

Measures, on the current hardware, for each trained model:
  * inference latency (per-record, ms) and throughput (records/sec)
  * peak memory during a batch inference (via tracemalloc)
  * model size on disk (bytes)
  * OVERHEAD added by the trustworthiness components (uncertainty + trust score)
    expressed as extra time per record beyond raw predict_proba.

Latency is measured over repeated runs on a fixed batch; mean and std reported.
Hardware details are captured for the paper's reproducibility section.
"""
from __future__ import annotations

import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config_loader import Config
from .datasets import load_bundle
from .preprocessing import load_pipeline, transform
from .trust_score import fit_normalisers, weighted_trust_score
from .uncertainty import predictive_entropy
from .utils import get_logger, write_json

LOG = get_logger("trust_def.efficiency")


def _hardware() -> dict[str, Any]:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    return info


def _time_calls(fn, n_repeat: int) -> tuple[float, float]:
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    arr = np.array(times)
    return float(arr.mean()), float(arr.std())


def run(config: Config, n_repeat: int = 5, batch_size: int = 50000) -> Path:
    seed = config.primary_seed
    bundle = load_bundle(config)
    pipe = load_pipeline(config)
    features = config.model_features

    test = bundle["test"]
    X_raw = test.X[features].to_numpy(dtype="float64")
    if len(X_raw) > batch_size:
        X_raw = X_raw[:batch_size]
    Xt = transform(config, pipe, test.X.iloc[: len(X_raw)])
    weights = config["trust"]["weighted_score"]

    models = [m for m in ("logreg", "random_forest", "lightgbm") if config["models"][m].get("enabled")]
    tasks = [t for t in ("binary", "multiclass") if config["tasks"].get(t)]

    results: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "hardware": _hardware(),
        "batch_size": int(len(X_raw)),
        "n_repeat": n_repeat,
        "models": [],
    }

    for model in models:
        for task in tasks:
            mp = (config.path("processed_dir") / "models"
                  / f"{config['dataset']['name']}_{model}_{task}_seed{seed}.joblib")
            if not mp.exists():
                continue
            clf = joblib.load(mp)
            norms = fit_normalisers(clf.predict_proba(Xt[:1000]))

            # 1. raw predict_proba latency
            mean_pp, std_pp = _time_calls(lambda: clf.predict_proba(Xt), n_repeat)

            # 2. trust pipeline latency (proba + entropy + trust score)
            def trust_call():
                p = clf.predict_proba(Xt)
                predictive_entropy(p)
                weighted_trust_score(p, norms, None, None, weights)

            mean_tr, std_tr = _time_calls(trust_call, n_repeat)

            # 3. peak memory during a single batch inference
            tracemalloc.start()
            clf.predict_proba(Xt)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            n = len(Xt)
            entry = {
                "model": model, "task": task,
                "model_size_bytes": int(mp.stat().st_size),
                "predict_proba": {
                    "batch_mean_s": mean_pp, "batch_std_s": std_pp,
                    "latency_ms_per_record": 1000 * mean_pp / n,
                    "throughput_rec_per_s": n / mean_pp if mean_pp > 0 else None,
                },
                "trust_pipeline": {
                    "batch_mean_s": mean_tr, "batch_std_s": std_tr,
                    "latency_ms_per_record": 1000 * mean_tr / n,
                },
                "trust_overhead": {
                    "extra_ms_per_record": 1000 * (mean_tr - mean_pp) / n,
                    "relative_overhead_pct": 100 * (mean_tr - mean_pp) / mean_pp if mean_pp > 0 else None,
                },
                "peak_memory_mb": peak / 1e6,
            }
            results["models"].append(entry)
            LOG.info(
                "%s/%s: %.4f ms/rec (raw), overhead %.4f ms/rec (%.1f%%), size %.1f MB",
                model, task, entry["predict_proba"]["latency_ms_per_record"],
                entry["trust_overhead"]["extra_ms_per_record"],
                entry["trust_overhead"]["relative_overhead_pct"] or 0.0,
                entry["model_size_bytes"] / 1e6,
            )

    out = config.path("metrics_dir") / f"efficiency_{config['dataset']['name']}.json"
    write_json(results, out)
    LOG.info("Efficiency metrics -> %s", out)
    return out
