"""Phase 3 — leakage-aware splitting.

Produces train / calibration / validation / test partitions with:
  * deterministic seeding
  * grouped splitting so flows sharing a host pair never straddle partitions
  * stratification by attack family where the strategy allows
  * an unknown-attack holdout: configured classes are removed from
    train/calibration/validation and routed only to a dedicated holdout set

Manifests (row-index arrays + metadata) are saved so splits are reproducible
and auditable, and so preprocessing/training read identical partitions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import read_csv, save_npz
from .utils import get_logger, write_json

LOG = get_logger("trust_def.split")

PARTITIONS = ("train", "calibration", "validation", "test")


def _group_ids(df: pd.DataFrame, group_cols: list[str]) -> np.ndarray:
    """Stable integer group id from one or more key columns."""
    present = [c for c in group_cols if c in df.columns]
    if not present:
        # no grouping info -> each row its own group (reduces to row-level split)
        return np.arange(len(df))
    key = df[present].astype(str).agg("|".join, axis=1)
    return key.astype("category").cat.codes.to_numpy()


def _assign_groups(
    groups: np.ndarray, fractions: dict[str, float], seed: int
) -> np.ndarray:
    """Assign each unique group to a partition, approximating fractions.

    Grouped assignment guarantees no group spans two partitions (leakage-safe).
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rng.shuffle(unique)
    # cumulative fraction boundaries in PARTITIONS order
    bounds = np.cumsum([fractions[p] for p in PARTITIONS])
    bounds = bounds / bounds[-1]
    pos = (np.arange(len(unique)) + 0.5) / len(unique)
    part_idx = np.searchsorted(bounds, pos, side="right")
    part_idx = np.clip(part_idx, 0, len(PARTITIONS) - 1)
    group_to_part = dict(zip(unique.tolist(), part_idx.tolist()))
    return np.array([group_to_part[g] for g in groups], dtype=np.int8)


def _stratified_random(
    labels: np.ndarray, fractions: dict[str, float], seed: int
) -> np.ndarray:
    """Row-level stratified assignment to partitions."""
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(labels), dtype=np.int8)
    bounds = np.cumsum([fractions[p] for p in PARTITIONS])
    bounds = bounds / bounds[-1]
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        pos = (np.arange(len(idx)) + 0.5) / len(idx)
        part_idx = np.clip(np.searchsorted(bounds, pos, side="right"), 0, len(PARTITIONS) - 1)
        assignment[idx] = part_idx
    return assignment


def make_splits(config: Config, df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compute partition assignments and the unknown-attack holdout.

    Returns a dict with integer row-index arrays per partition plus the
    unknown-attack holdout indices and metadata.
    """
    scfg = config["split"]
    seed = config.primary_seed
    strategy = scfg["strategy"]
    fractions = scfg["fractions"]
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split.fractions must sum to 1.0, got {total}")

    if df is None:
        # Load the SAME working frame the data loader will use (shared subsample).
        from .datasets import load_working_frame

        usecols = list(
            {config.multiclass_label_col, config.binary_label_col, *config.group_key_features}
        )
        df = load_working_frame(config, usecols)

    mc_col = config.multiclass_label_col
    mc = df[mc_col].to_numpy()

    # --- unknown-attack holdout ------------------------------------------
    held_out = set(config["unknown_attack"].get("held_out_classes", []))
    holdout_mask = np.isin(mc, list(held_out)) if held_out else np.zeros(len(df), bool)
    known_idx = np.where(~holdout_mask)[0]
    holdout_idx = np.where(holdout_mask)[0]

    known_df = df.iloc[known_idx]

    # --- partition the KNOWN rows ----------------------------------------
    if strategy == "grouped":
        groups = _group_ids(known_df, config.group_key_features)
        assign = _assign_groups(groups, fractions, seed)
    elif strategy == "random":
        assign = _stratified_random(known_df[mc_col].to_numpy(), fractions, seed)
    elif strategy == "temporal":
        # Temporal ordering requires a timestamp column; NF-v2 drops timestamps,
        # so we fall back to a deterministic order-preserving split and flag it.
        LOG.warning("temporal strategy requested but NF-v2 lacks timestamps; using row order.")
        n = len(known_df)
        bounds = (np.cumsum([fractions[p] for p in PARTITIONS]) / 1.0 * n).astype(int)
        assign = np.zeros(n, dtype=np.int8)
        prev = 0
        for i, b in enumerate(bounds):
            assign[prev:b] = i
            prev = b
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    result: dict[str, Any] = {"strategy": strategy, "seed": seed, "fractions": fractions}
    for i, part in enumerate(PARTITIONS):
        result[part] = known_idx[assign == i].astype(np.int64)
    result["unknown_holdout"] = holdout_idx.astype(np.int64)
    result["held_out_classes"] = sorted(held_out)

    # --- leakage safety invariant: known partitions must be disjoint ------
    _assert_disjoint({p: result[p] for p in PARTITIONS})

    return result


def _assert_disjoint(parts: dict[str, np.ndarray]) -> None:
    seen: set[int] = set()
    for name, idx in parts.items():
        s = set(idx.tolist())
        overlap = seen & s
        if overlap:
            raise AssertionError(f"Partition {name} overlaps earlier partitions ({len(overlap)} rows)")
        seen |= s


def audit_host_pair_overlap(
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    group_cols: list[str],
) -> dict[str, Any]:
    """Audit host-pair separation across known partitions and against unknown_holdout."""
    present = [c for c in group_cols if c in df.columns]
    if not present:
        raise ValueError(f"Group columns {group_cols} missing from dataframe columns {list(df.columns)}")
    pair_series = df[present].astype(str).agg("|".join, axis=1).to_numpy()

    part_pairs: dict[str, set[str]] = {}
    for p in PARTITIONS:
        if p in splits:
            part_pairs[p] = set(pair_series[splits[p]].tolist())

    known_pairwise_overlap: dict[str, int] = {}
    p_names = list(part_pairs.keys())
    for i, a in enumerate(p_names):
        for b in p_names[i + 1 :]:
            ov = len(part_pairs[a] & part_pairs[b])
            if ov > 0:
                known_pairwise_overlap[f"{a}&{b}"] = int(ov)

    all_known_pairs: set[str] = set().union(*part_pairs.values()) if part_pairs else set()
    unk_idx = splits.get("unknown_holdout", np.empty(0, dtype=np.int64))
    unk_pairs_arr = pair_series[unk_idx] if len(unk_idx) else np.empty(0, dtype=object)
    unk_pair_set = set(unk_pairs_arr.tolist())
    ov_with_known = unk_pair_set & all_known_pairs
    disjoint_pairs = unk_pair_set - all_known_pairs
    n_unk = int(len(unk_idx))
    ov_flows = int(sum(1 for x in unk_pairs_arr.tolist() if x in ov_with_known))
    disjoint_flows = n_unk - ov_flows

    return {
        "group_keys": present,
        "known_partitions_host_pair_isolated": len(known_pairwise_overlap) == 0,
        "known_partition_pairwise_pair_overlap": known_pairwise_overlap,
        "known_total_unique_pairs": len(all_known_pairs),
        "unknown_holdout_unique_pairs": len(unk_pair_set),
        "unknown_holdout_total_flows": n_unk,
        "unknown_overlap_with_known_pairs": len(ov_with_known),
        "unknown_overlap_with_known_flows": ov_flows,
        "unknown_overlap_with_known_pct": float(100.0 * ov_flows / n_unk) if n_unk else 0.0,
        "unknown_strictly_disjoint_pairs": len(disjoint_pairs),
        "unknown_strictly_disjoint_flows": disjoint_flows,
        "unknown_strictly_disjoint_pct": float(100.0 * disjoint_flows / n_unk) if n_unk else 0.0,
    }


def partition_stats(config: Config, splits: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    mc_col = config.multiclass_label_col
    stats: dict[str, Any] = {}
    for part in (*PARTITIONS, "unknown_holdout"):
        idx = splits[part]
        sub = df.iloc[idx]
        stats[part] = {
            "n": int(len(idx)),
            "class_counts": {str(k): int(v) for k, v in sub[mc_col].value_counts().items()},
        }
    return stats


def run(config: Config) -> Path:
    scfg = config["split"]
    from .datasets import load_working_frame

    usecols = list(
        {config.multiclass_label_col, config.binary_label_col, *config.group_key_features}
    )
    df = load_working_frame(config, usecols)

    splits = make_splits(config, df=df)
    stats = partition_stats(config, splits, df)
    overlap_audit = audit_host_pair_overlap(df, splits, config.group_key_features)

    # Save index arrays (npz) + human-readable manifest (json).
    mdir = config.path("manifests_dir")
    npz_path = mdir / f"splits_{config['dataset']['name']}.npz"
    save_npz(npz_path, **{k: v for k, v in splits.items() if isinstance(v, np.ndarray)})

    manifest = {
        "dataset": config["dataset"]["name"],
        "strategy": splits["strategy"],
        "seed": splits["seed"],
        "fractions": splits["fractions"],
        "held_out_classes": splits["held_out_classes"],
        "n_rows_considered": int(len(df)),
        "partition_stats": stats,
        "host_pair_audit": overlap_audit,
        "index_file": str(npz_path),
    }
    manifest_path = mdir / f"splits_{config['dataset']['name']}.json"
    write_json(manifest, manifest_path)
    LOG.info("Splits written: %s (indices) / %s (manifest)", npz_path, manifest_path)
    for part in (*PARTITIONS, "unknown_holdout"):
        LOG.info("  %-16s n=%d", part, stats[part]["n"])
    return manifest_path
