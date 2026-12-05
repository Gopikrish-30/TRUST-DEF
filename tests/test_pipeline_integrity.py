"""Integration, sampling, leakage-detection, and provenance-invalidation tests."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trust_def.config_loader import Config
from trust_def.data_audit import audit
from trust_def.datasets import DataBundle, Partition
from trust_def.drift import feature_drift, js_divergence
from trust_def.splitting import PARTITIONS, audit_host_pair_overlap, make_splits
from trust_def.train_baselines import train_one
from trust_def.unknown_attack import known_vs_unknown
from trust_def.utils import write_json


def _write_synthetic_csv_and_config(tmp_path: Path, config: Config, rows: pd.DataFrame) -> Config:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "synthetic.csv"
    rows.to_csv(csv_path, index=False)

    d = copy.deepcopy(config.raw)
    d["dataset"]["name"] = "SYNTH"
    d["dataset"]["raw_csv"] = "data/raw/synthetic.csv"
    d["dataset"]["expected_rows"] = len(rows)
    d["dataset"]["classes"] = {
        str(k): int(v) for k, v in rows[config.multiclass_label_col].value_counts().items()
    }
    d["models"]["logreg"] = {"enabled": True, "max_iter": 200, "C": 1.0, "n_jobs": 1}
    d["paths"] = {
        "interim_dir": "data/interim",
        "processed_dir": "data/processed",
        "manifests_dir": "data/manifests",
        "outputs_dir": "outputs",
        "predictions_dir": "outputs/predictions",
        "metrics_dir": "outputs/metrics",
        "figures_dir": "outputs/figures",
        "tables_dir": "outputs/tables",
        "logs_dir": "experiments/logs",
    }
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "synth.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return Config.load(cfg_path)


# ---- 1. Chunked reservoir sampling in data_audit.py -------------------------

def test_data_audit_samples_uniformly_across_multiple_chunks(tmp_path, config, synthetic_df):
    cfg = _write_synthetic_csv_and_config(tmp_path, config, synthetic_df)
    rep1 = audit(cfg, chunk_size=1000, sample_cap=500, sample_seed=0)
    rep2 = audit(cfg, chunk_size=1000, sample_cap=500, sample_seed=0)

    lk = rep1["leakage"]
    assert lk["sampling_method"] == "uniform_priority_reservoir"
    assert lk["correlation_sample_size"] == 500
    assert lk["n_chunks_processed"] == 4
    # Must sample across ALL 4 chunks rather than stopping in chunk 0
    assert lk["n_chunks_represented_in_sample"] == 4
    # Same seed -> identical correlations
    assert lk["label_correlation"] == rep2["leakage"]["label_correlation"]


def test_data_audit_reservoir_matches_exact_full_stream_priority(tmp_path, config, synthetic_df):
    """Regression test: multi-chunk reservoir keys must stay aligned with kept rows across >2 chunks."""
    n = 500
    chunk_size = 100
    sample_cap = 120
    sample_seed = 7
    df = synthetic_df.iloc[:n].copy().reset_index(drop=True)
    # Encode row identity into IN_BYTES and use nonlinear signal in Label so wrong-row evictions shift corr.
    row_id = np.arange(n, dtype=float)
    df["IN_BYTES"] = row_id
    df[config.binary_label_col] = ((np.sin(row_id * 0.37) > 0.0)).astype(int)

    cfg = _write_synthetic_csv_and_config(tmp_path, config, df)
    rep = audit(cfg, chunk_size=chunk_size, sample_cap=sample_cap, sample_seed=sample_seed)
    assert rep["leakage"]["n_chunks_processed"] == 5

    # Exact unchunked priority reference using identical RNG chunk key draws
    ref_rng = np.random.default_rng(sample_seed)
    all_keys = np.concatenate([ref_rng.random(chunk_size) for _ in range(5)])
    true_keep = np.argpartition(all_keys, sample_cap - 1)[:sample_cap]
    expected_r = round(
        float(
            np.corrcoef(
                row_id[true_keep],
                df[config.binary_label_col].to_numpy(dtype=float)[true_keep],
            )[0, 1]
        ),
        4,
    )
    assert rep["leakage"]["label_correlation"]["IN_BYTES"] == expected_r


def test_data_audit_handles_small_single_chunk_and_empty(tmp_path, config, synthetic_df):
    small_df = synthetic_df.iloc[:150].copy()
    cfg_small = _write_synthetic_csv_and_config(tmp_path, config, small_df)
    rep_small = audit(cfg_small, chunk_size=1000, sample_cap=500, sample_seed=0)
    assert rep_small["rows"]["observed"] == 150
    assert rep_small["leakage"]["correlation_sample_size"] == 150
    assert rep_small["leakage"]["n_chunks_represented_in_sample"] == 1

    empty_df = synthetic_df.iloc[:0].copy()
    cfg_empty = _write_synthetic_csv_and_config(tmp_path / "empty", config, empty_df)
    rep_empty = audit(cfg_empty, chunk_size=1000, sample_cap=500, sample_seed=0)
    assert rep_empty["rows"]["observed"] == 0
    assert rep_empty["leakage"]["correlation_sample_size"] == 0
    assert rep_empty["quality"]["duplicate_fraction"] == 0.0


def test_data_audit_detects_injected_target_leakage(tmp_path, config, synthetic_df):
    leaky = synthetic_df.copy()
    # Inject perfect linear target leakage into a numeric feature
    leaky["IN_BYTES"] = leaky[config.binary_label_col].astype(float) * 100.0
    cfg = _write_synthetic_csv_and_config(tmp_path, config, leaky)
    rep = audit(cfg, chunk_size=1000, sample_cap=500, sample_seed=0)
    assert "IN_BYTES" in rep["leakage"]["high_correlation_flagged"]
    assert abs(rep["leakage"]["high_correlation_flagged"]["IN_BYTES"]) > 0.9


# ---- 2. Host-pair overlap detection & injected split leakage ----------------

def test_host_pair_overlap_audit_detects_clean_vs_injected_leakage(config, synthetic_df):
    s = make_splits(config, df=synthetic_df)
    clean_audit = audit_host_pair_overlap(synthetic_df, s, config.group_key_features)
    assert clean_audit["known_partitions_host_pair_isolated"] is True
    assert clean_audit["known_partition_pairwise_pair_overlap"] == {}

    # Inject a test row's host pair into train by modifying group columns on 1 train row
    leaky_df = synthetic_df.copy()
    t0 = int(s["train"][0])
    te0 = int(s["test"][0])
    leaky_df.loc[t0, config.group_key_features] = leaky_df.loc[te0, config.group_key_features].values
    bad_audit = audit_host_pair_overlap(leaky_df, s, config.group_key_features)
    assert bad_audit["known_partitions_host_pair_isolated"] is False
    assert "train&test" in bad_audit["known_partition_pairwise_pair_overlap"]
    assert bad_audit["known_partition_pairwise_pair_overlap"]["train&test"] >= 1


# ---- 3. Artifact provenance verification & invalidation ---------------------

def _small_bundle_and_xt(config: Config, df: pd.DataFrame) -> tuple[DataBundle, dict[str, np.ndarray]]:
    splits = make_splits(config, df=df)
    bundle = DataBundle(model_features=config.model_features)
    Xt: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(11)
    for part in ("train", "calibration", "validation", "test", "unknown_holdout"):
        idx = splits[part]
        sub = df.iloc[idx]
        bundle.partitions[part] = Partition(
            X=sub[config.model_features].reset_index(drop=True),
            y_binary=sub[config.binary_label_col].to_numpy(),
            y_multiclass=sub[config.multiclass_label_col].to_numpy(),
            index=idx,
        )
        Xt[part] = rng.normal(size=(len(idx), len(config.model_features))).astype("float32")
    return bundle, Xt


def test_train_one_provenance_reuse_and_invalidation(tmp_path, config, synthetic_df):
    cfg = _write_synthetic_csv_and_config(tmp_path, config, synthetic_df)
    bundle, Xt = _small_bundle_and_xt(cfg, synthetic_df)
    mdir = cfg.path("manifests_dir")
    mdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mdir / "splits_SYNTH.npz", test=bundle["test"].index)

    art1 = train_one(cfg, bundle, Xt, "logreg", "binary", seed=42)
    prov_path = Path(art1["provenance_path"])
    assert prov_path.exists()
    ts1 = art1["provenance"]["timestamp_utc"]

    # Identical state -> reuses exact artifact (timestamp preserved)
    art2 = train_one(cfg, bundle, Xt, "logreg", "binary", seed=42)
    assert art2["provenance"]["timestamp_utc"] == ts1

    # 1) Stale config (changed C) -> invalidates, archives stale, retrains
    cfg_mod = Config.load(cfg.source_path)
    cfg_mod._d["models"]["logreg"]["C"] = 0.25
    art3 = train_one(cfg_mod, bundle, Xt, "logreg", "binary", seed=42)
    assert art3["provenance"]["timestamp_utc"] != ts1
    assert any(p.name.startswith("SYNTH_logreg_binary_seed42.joblib.stale_") for p in prov_path.parent.iterdir())

    # 2) Stale split manifest -> invalidates
    ts3 = art3["provenance"]["timestamp_utc"]
    np.savez_compressed(mdir / "splits_SYNTH.npz", test=np.array([0, 1, 2]))
    art4 = train_one(cfg_mod, bundle, Xt, "logreg", "binary", seed=42)
    assert art4["provenance"]["timestamp_utc"] != ts3

    # 3) Stale dataset -> invalidates
    ts4 = art4["provenance"]["timestamp_utc"]
    cfg_mod.raw_csv_path().write_text("corrupted_or_changed,csv\n1,2\n", encoding="utf-8")
    art5 = train_one(cfg_mod, bundle, Xt, "logreg", "binary", seed=42)
    assert art5["provenance"]["timestamp_utc"] != ts4

    # 4) Missing provenance sidecar -> refuses unsafe reuse and retrains
    ts5 = art5["provenance"]["timestamp_utc"]
    Path(art5["provenance_path"]).unlink()
    art6 = train_one(cfg_mod, bundle, Xt, "logreg", "binary", seed=42)
    assert art6["provenance"]["timestamp_utc"] != ts5


# ---- 4. Unknown-attack & drift module sanity checks -------------------------

def test_known_vs_unknown_separates_high_entropy_holdout():
    rng = np.random.default_rng(0)
    p_val = np.tile([0.05, 0.95], (200, 1))
    p_known = np.tile([0.05, 0.95], (200, 1))
    p_unk = np.tile([0.48, 0.52], (100, 1)) + rng.uniform(-0.01, 0.01, size=(100, 2))
    p_unk /= p_unk.sum(axis=1, keepdims=True)
    res = known_vs_unknown(p_known, p_unk, p_val, target_fpr=0.05)
    assert res["entropy"]["auroc"] > 0.99
    assert res["entropy"]["unknown_recall"] > 0.95
    assert res["entropy"]["known_false_positive_rate"] <= 0.1


def test_drift_feature_drift_summary_flags_shifted_features():
    rng = np.random.default_rng(9)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(0, 1, 1000)})
    cur = pd.DataFrame({"a": rng.normal(4, 1, 1000), "b": rng.normal(0, 1, 1000)})
    out = feature_drift(ref, cur, ["a", "b"])
    assert out["summary"]["features_psi_gt_0.25"] >= 1
    assert js_divergence(ref["a"].to_numpy(), cur["a"].to_numpy()) > 0.1
