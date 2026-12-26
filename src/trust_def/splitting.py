"""Phase 3 — leakage-aware splitting (Stage 3B strictly overlap-free protocol).

Produces train / calibration / validation / test / unknown_holdout partitions with:
  * deterministic seeding
  * grouped splitting so flows sharing a host pair never straddle known partitions
  * strictly overlap-free unknown-attack holdout (Approach A): known-class rows
    sharing a host pair with any held-out attack flow are excluded from known
    partitions and tracked explicitly in ``excluded_overlap`` + ``exclusion_summary``
  * manifest audit verifying zero overlap across all partitions directly from data
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import file_size_bytes, save_npz, sha256_file
from .utils import get_logger, write_json

LOG = get_logger("trust_def.split")

PARTITIONS = ("train", "calibration", "validation", "test")


def _pair_strings(df: pd.DataFrame, group_cols: list[str]) -> np.ndarray:
    if len(df) == 0:
        return np.empty(0, dtype=str)
    present = [c for c in group_cols if c in df.columns]
    if not present:
        return np.arange(len(df)).astype(str)
    joined = df[present[0]].astype(str)
    for col in present[1:]:
        joined = joined + "|" + df[col].astype(str)
    return joined.to_numpy()


def _group_ids(df: pd.DataFrame, group_cols: list[str]) -> np.ndarray:
    """Stable integer group id from one or more key columns."""
    if len(df) == 0:
        return np.empty(0, dtype=np.int64)
    present = [c for c in group_cols if c in df.columns]
    if not present:
        return np.arange(len(df))
    joined = df[present[0]].astype(str)
    for col in present[1:]:
        joined = joined + "|" + df[col].astype(str)
    return joined.astype("category").cat.codes.to_numpy()


def _assign_groups(
    groups: np.ndarray, fractions: dict[str, float], seed: int
) -> np.ndarray:
    """Assign each unique group to a partition, approximating fractions.

    Grouped assignment guarantees no group spans two partitions (leakage-safe).
    """
    if len(groups) == 0:
        return np.empty(0, dtype=np.int8)
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rng.shuffle(unique)
    bounds = np.cumsum([fractions[p] for p in PARTITIONS])
    bounds = bounds / bounds[-1]
    pos = (np.arange(len(unique)) + 0.5) / len(unique)
    part_idx = np.searchsorted(bounds, pos, side="right")
    part_idx = np.clip(part_idx, 0, len(PARTITIONS) - 1).astype(np.int8)
    if np.issubdtype(groups.dtype, np.integer) and int(unique.min()) >= 0 and int(unique.max()) <= len(groups) + 1024:
        lut = np.empty(int(unique.max()) + 1, dtype=np.int8)
        lut[unique] = part_idx
        return lut[groups]
    group_to_part = dict(zip(unique.tolist(), part_idx.tolist()))
    return np.array([group_to_part[g] for g in groups], dtype=np.int8)


def _stratified_random(
    labels: np.ndarray, fractions: dict[str, float], seed: int
) -> np.ndarray:
    """Row-level stratified assignment to partitions."""
    if len(labels) == 0:
        return np.empty(0, dtype=np.int8)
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


def _class_dist(labels: np.ndarray) -> dict[str, dict[str, Any]]:
    n = int(len(labels))
    if n == 0:
        return {}
    vals, cnts = np.unique(labels.astype(str), return_counts=True)
    return {
        str(k): {"count": int(c), "pct": float(100.0 * c / n)}
        for k, c in zip(vals, cnts)
    }


def make_splits(config: Config, df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compute partition assignments, unknown holdout, and overlap-free exclusions.

    When ``unknown_attack.isolate_host_pairs`` is true (Approach A), known-class
    observations whose host pair appears in ``unknown_holdout`` are excluded from
    known partitions and recorded explicitly under ``excluded_overlap``.
    """
    scfg = config["split"]
    seed = config.primary_seed
    strategy = scfg["strategy"]
    fractions = scfg["fractions"]
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split.fractions must sum to 1.0, got {total}")

    if df is None:
        from .datasets import load_working_frame

        usecols = list(
            {config.multiclass_label_col, config.binary_label_col, *config.group_key_features}
        )
        df = load_working_frame(config, usecols)

    mc_col = config.multiclass_label_col
    mc = df[mc_col].to_numpy()
    n_total = len(df)

    u_cfg = config.get("unknown_attack", {})
    held_out = set(u_cfg.get("held_out_classes", []))
    isolate_unk_pairs = bool(u_cfg.get("isolate_host_pairs", True))
    overlap_policy = str(u_cfg.get("overlap_policy", "exclude_conflicting_known_flows"))
    if isolate_unk_pairs and overlap_policy != "exclude_conflicting_known_flows":
        raise ValueError(f"Unsupported overlap_policy: {overlap_policy}")

    holdout_mask = np.isin(mc, list(held_out)) if held_out else np.zeros(n_total, dtype=bool)
    holdout_idx = np.where(holdout_mask)[0].astype(np.int64)

    present_gcols = [c for c in config.group_key_features if c in df.columns]
    if isolate_unk_pairs and present_gcols and len(holdout_idx) > 0:
        # Prefilter by src/dst sets first to keep peak memory tiny on 16.94M rows.
        unk_sub = df.iloc[holdout_idx]
        unk_pairs = set(_pair_strings(unk_sub, present_gcols).tolist())
        if len(present_gcols) == 2:
            c0, c1 = present_gcols
            s0 = {p.split("|", 1)[0] for p in unk_pairs}
            s1 = {p.split("|", 1)[1] for p in unk_pairs}
            cand_mask = (~holdout_mask) & df[c0].astype(str).isin(s0).to_numpy() & df[c1].astype(str).isin(s1).to_numpy()
        else:
            cand_mask = ~holdout_mask
        cand_idx = np.where(cand_mask)[0]
        if len(cand_idx) > 0:
            cand_pairs = _pair_strings(df.iloc[cand_idx], present_gcols)
            hit = np.isin(cand_pairs, list(unk_pairs))
            excluded_idx = cand_idx[hit].astype(np.int64)
        else:
            excluded_idx = np.empty(0, dtype=np.int64)
        conflict_mask = np.zeros(n_total, dtype=bool)
        conflict_mask[excluded_idx] = True
    else:
        excluded_idx = np.empty(0, dtype=np.int64)
        conflict_mask = np.zeros(n_total, dtype=bool)

    known_mask_all = ~holdout_mask
    known_idx = np.where(known_mask_all & (~conflict_mask))[0].astype(np.int64)
    known_df = df.iloc[known_idx]

    if strategy == "grouped":
        groups = _group_ids(known_df, config.group_key_features)
        assign = _assign_groups(groups, fractions, seed)
    elif strategy == "random":
        assign = _stratified_random(known_df[mc_col].to_numpy(), fractions, seed)
    elif strategy == "temporal":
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

    result: dict[str, Any] = {
        "strategy": strategy,
        "seed": seed,
        "fractions": fractions,
        "isolate_host_pairs": isolate_unk_pairs,
        "overlap_policy": overlap_policy if isolate_unk_pairs else "none",
    }
    for i, part in enumerate(PARTITIONS):
        result[part] = known_idx[assign == i].astype(np.int64)
    result["unknown_holdout"] = holdout_idx
    result["excluded_overlap"] = excluded_idx
    result["held_out_classes"] = sorted(held_out)

    # Wait-free vectorized uniqueness + disjointness check across all 16.94M rows
    all_parts = {
        **{p: result[p] for p in PARTITIONS},
        "unknown_holdout": result["unknown_holdout"],
        "excluded_overlap": result["excluded_overlap"],
    }
    _assert_disjoint(all_parts)
    total_accounted = sum(len(v) for v in all_parts.values())
    if total_accounted != n_total:
        raise AssertionError(f"Row conservation failed: {total_accounted} != {n_total}")

    # Verify host-pair isolation directly against df without duplicating 16.94M strings
    if strategy == "grouped" and present_gcols:
        hp_audit = audit_host_pair_overlap(df, result, config.group_key_features)
        if not hp_audit["known_partitions_host_pair_isolated"]:
            raise AssertionError(f"Known partition host-pair overlap detected: {hp_audit}")
        if isolate_unk_pairs and hp_audit["unknown_overlap_with_known_pairs"] != 0:
            raise AssertionError(f"Unknown-to-known host-pair overlap detected: {hp_audit}")
        result["host_pair_audit"] = hp_audit

    n_known_before = int(known_mask_all.sum())
    n_excluded = int(len(excluded_idx))
    ex_pairs_count = (
        int(df.iloc[excluded_idx][present_gcols].drop_duplicates().shape[0])
        if n_excluded > 0 and present_gcols
        else 0
    )
    result["exclusion_summary"] = {
        "policy": result["overlap_policy"],
        "reason": "known_class_flows_on_host_pairs_shared_with_unknown_holdout" if isolate_unk_pairs else "none",
        "n_total_dataset_rows": int(n_total),
        "n_known_before_exclusion": n_known_before,
        "n_excluded_known_flows": n_excluded,
        "n_known_after_exclusion": int(len(known_idx)),
        "n_unknown_holdout_flows": int(len(holdout_idx)),
        "excluded_pct_of_known": float(100.0 * n_excluded / n_known_before) if n_known_before else 0.0,
        "excluded_pct_of_total": float(100.0 * n_excluded / n_total) if n_total else 0.0,
        "excluded_unique_host_pairs": ex_pairs_count,
        "known_class_distribution_before_exclusion": _class_dist(mc[known_mask_all]),
        "excluded_class_distribution": _class_dist(mc[excluded_idx]),
        "known_class_distribution_after_exclusion": _class_dist(mc[known_idx]),
    }
    return result


def _assert_disjoint(parts: dict[str, np.ndarray]) -> None:
    if not parts:
        return
    arrays = [np.asarray(v, dtype=np.int64) for v in parts.values() if len(v) > 0]
    if not arrays:
        return
    combined = np.concatenate(arrays)
    combined.sort()
    if len(combined) > 1 and np.any(combined[1:] == combined[:-1]):
        # Identify exact offending partition for clear error reporting
        seen: set[int] = set()
        for name, idx in parts.items():
            if len(idx) != len(np.unique(idx)):
                raise AssertionError(f"Partition {name} contains duplicate row indices")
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

    def _pair_set(idx: np.ndarray) -> set[tuple]:
        if len(idx) == 0:
            return set()
        uniq_df = df.iloc[idx][present].astype(str).drop_duplicates()
        return set(uniq_df.itertuples(index=False, name=None))

    part_pairs: dict[str, set[tuple]] = {}
    for p in PARTITIONS:
        if p in splits:
            part_pairs[p] = _pair_set(splits[p])

    known_pairwise_overlap: dict[str, int] = {}
    p_names = list(part_pairs.keys())
    for i, a in enumerate(p_names):
        for b in p_names[i + 1 :]:
            ov = len(part_pairs[a] & part_pairs[b])
            if ov > 0:
                known_pairwise_overlap[f"{a}&{b}"] = int(ov)

    all_known_pairs: set[tuple] = set().union(*part_pairs.values()) if part_pairs else set()
    unk_idx = splits.get("unknown_holdout", np.empty(0, dtype=np.int64))
    n_unk = int(len(unk_idx))
    if n_unk > 0:
        unk_sub = df.iloc[unk_idx][present].astype(str)
        unk_vc = unk_sub.value_counts()
        unk_pair_set = set(unk_vc.index.tolist())
        ov_with_known = unk_pair_set & all_known_pairs
        disjoint_pairs = unk_pair_set - all_known_pairs
        ov_flows = int(sum(unk_vc[p] for p in ov_with_known))
        disjoint_flows = n_unk - ov_flows
    else:
        unk_pair_set = set()
        ov_with_known = set()
        disjoint_pairs = set()
        ov_flows = 0
        disjoint_flows = 0

    return {
        "group_keys": present,
        "known_partitions_host_pair_isolated": len(known_pairwise_overlap) == 0,
        "known_partition_pairwise_pair_overlap": known_pairwise_overlap,
        "known_total_unique_pairs": len(all_known_pairs),
        "per_known_partition_unique_pairs": {p: len(part_pairs[p]) for p in PARTITIONS if p in part_pairs},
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
    for part in (*PARTITIONS, "unknown_holdout", "excluded_overlap"):
        idx = splits[part]
        sub = df.iloc[idx]
        stats[part] = {
            "n": int(len(idx)),
            "class_counts": {str(k): int(v) for k, v in sub[mc_col].value_counts().items()},
        }
    return stats


def run(config: Config) -> Path:
    from .datasets import load_working_frame

    usecols = list(
        {config.multiclass_label_col, config.binary_label_col, *config.group_key_features}
    )
    df = load_working_frame(config, usecols)

    splits = make_splits(config, df=df)
    stats = partition_stats(config, splits, df)
    overlap_audit = splits.get("host_pair_audit") or audit_host_pair_overlap(df, splits, config.group_key_features)

    mdir = config.path("manifests_dir")
    npz_path = mdir / f"splits_{config['dataset']['name']}.npz"
    save_npz(npz_path, **{k: v for k, v in splits.items() if isinstance(v, np.ndarray)})
    npz_sha256 = sha256_file(npz_path)

    csv_path = config.raw_csv_path()
    manifest = {
        "dataset": config["dataset"]["name"],
        "dataset_size_bytes": file_size_bytes(csv_path) if csv_path.exists() else None,
        "strategy": splits["strategy"],
        "seed": splits["seed"],
        "fractions": splits["fractions"],
        "held_out_classes": splits["held_out_classes"],
        "isolate_host_pairs": splits["isolate_host_pairs"],
        "overlap_policy": splits["overlap_policy"],
        "n_rows_considered": int(len(df)),
        "partition_stats": stats,
        "exclusion_summary": splits["exclusion_summary"],
        "host_pair_audit": overlap_audit,
        "index_file": str(npz_path),
        "index_file_sha256": npz_sha256,
    }
    manifest_path = mdir / f"splits_{config['dataset']['name']}.json"
    write_json(manifest, manifest_path)
    LOG.info("Splits written: %s (sha256=%s) / %s", npz_path, npz_sha256[:12], manifest_path)
    for part in (*PARTITIONS, "unknown_holdout", "excluded_overlap"):
        LOG.info("  %-16s n=%d", part, stats[part]["n"])
    return manifest_path
