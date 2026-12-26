"""Materialise train/calibration/validation/test/holdout partitions.

Reads the saved split indices and slices the raw CSV into in-memory frames.
Uses bounded chunked float32 streaming for full-dataset runs so peak RAM stays
safely under the 7.65 GB budget even on 16.94M-row NF-ToN-IoT-v2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import load_npz, read_csv, read_csv_chunks
from .splitting import PARTITIONS
from .utils import get_logger

LOG = get_logger("trust_def.datasets")


@dataclass
class Partition:
    X: pd.DataFrame
    y_binary: np.ndarray
    y_multiclass: np.ndarray
    index: np.ndarray


@dataclass
class DataBundle:
    partitions: dict[str, Partition] = field(default_factory=dict)
    model_features: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Partition:
        return self.partitions[name]


def load_split_indices(config: Config) -> dict[str, np.ndarray]:
    path = config.path("manifests_dir") / f"splits_{config['dataset']['name']}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Split indices not found: {path}. Run the 'split' step first.")
    return load_npz(path)


def subsample_row_positions(config: Config) -> np.ndarray | None:
    """Deterministic working-set row positions into the full CSV."""
    n_sub = config["split"].get("dev_subsample_rows")
    if not n_sub:
        return None
    mc_col = config.multiclass_label_col
    labels = read_csv(config.raw_csv_path(), usecols=[mc_col])[mc_col].to_numpy()
    n_total = len(labels)
    if n_sub >= n_total:
        return None

    stratified = config["split"].get("dev_subsample_stratified", True)
    rng = np.random.default_rng(config.primary_seed)
    if not stratified:
        pos = rng.choice(n_total, size=n_sub, replace=False)
        return np.sort(pos)

    classes, counts = np.unique(labels, return_counts=True)
    frac = n_sub / n_total
    picks: list[np.ndarray] = []
    for cls, cnt in zip(classes, counts):
        idx = np.where(labels == cls)[0]
        take = max(1, int(round(cnt * frac)))
        take = min(take, len(idx))
        picks.append(rng.choice(idx, size=take, replace=False))
    pos = np.concatenate(picks)
    return np.sort(pos)


def load_working_frame(config: Config, usecols: list[str]) -> pd.DataFrame:
    """Load the working frame (full or deterministic stratified subsample)."""
    positions = subsample_row_positions(config)
    df = read_csv(config.raw_csv_path(), usecols=usecols)
    if positions is not None:
        df = df.iloc[positions].reset_index(drop=True)
    return df


def _load_bundle_chunked_float32(
    config: Config,
    splits: dict[str, np.ndarray],
    names: list[str],
    chunk_size: int = 1_000_000,
) -> DataBundle:
    """Stream full CSV in chunks casting kept model features straight to float32."""
    features = config.model_features
    bin_col = config.binary_label_col
    mc_col = config.multiclass_label_col
    usecols = list({*features, bin_col, mc_col})
    fdtype = config["preprocessing"].get("float_dtype", "float32")
    fd_np = np.dtype(fdtype)
    needs_clip = np.issubdtype(fd_np, np.floating) and fd_np != np.float64
    if needs_clip:
        finfo = np.finfo(fd_np)
        lo_f, hi_f = float(finfo.min), float(finfo.max)

    active_names = [n for n in names if n in splits]
    max_idx = max((int(splits[n].max()) for n in active_names if len(splits[n]) > 0), default=-1)
    n_total_needed = max_idx + 1

    row_part = np.full(n_total_needed, -1, dtype=np.int8)
    row_slot = np.full(n_total_needed, -1, dtype=np.int32)
    x_bufs: list[np.ndarray] = []
    yb_bufs: list[np.ndarray] = []
    ym_bufs: list[np.ndarray] = []

    for pid, name in enumerate(active_names):
        idx = splits[name]
        if len(idx) > 0:
            row_part[idx] = pid
            row_slot[idx] = np.arange(len(idx), dtype=np.int32)
        x_bufs.append(np.empty((len(idx), len(features)), dtype=fdtype))
        yb_bufs.append(np.empty(len(idx), dtype=np.int64))
        ym_bufs.append(np.empty(len(idx), dtype=object))

    offset = 0
    for chunk in read_csv_chunks(config.raw_csv_path(), usecols=usecols, chunk_size=chunk_size):
        m = len(chunk)
        if m == 0 or offset >= n_total_needed:
            offset += m
            continue
        end = min(offset + m, n_total_needed)
        span = end - offset
        rp = row_part[offset:end]
        rs = row_slot[offset:end]

        for pid in range(len(active_names)):
            mask = rp == pid
            if not mask.any():
                continue
            pos_local = np.flatnonzero(mask)
            slots = rs[mask]
            sub = chunk.iloc[pos_local]
            sub_x = sub[features].to_numpy(dtype="float64", copy=False)
            if needs_clip:
                sub_x = np.clip(sub_x, lo_f, hi_f)
            x_bufs[pid][slots] = sub_x.astype(fdtype, copy=False)
            yb_bufs[pid][slots] = sub[bin_col].to_numpy()
            ym_bufs[pid][slots] = sub[mc_col].astype(str).to_numpy()
        offset += m

    del row_part, row_slot
    gc.collect()

    bundle = DataBundle(model_features=features)
    for pid, name in enumerate(active_names):
        idx = splits[name]
        ym = ym_bufs[pid].astype(str)
        df_x = pd.DataFrame(x_bufs[pid], columns=features, copy=False)
        bundle.partitions[name] = Partition(
            X=df_x,
            y_binary=yb_bufs[pid],
            y_multiclass=ym,
            index=idx,
        )
        LOG.info("loaded partition %-16s n=%d (chunked %s)", name, len(idx), fdtype)
    return bundle


def load_bundle(config: Config) -> DataBundle:
    splits = load_split_indices(config)
    names = list(PARTITIONS) + ["unknown_holdout"]
    positions = subsample_row_positions(config)
    if positions is None:
        return _load_bundle_chunked_float32(config, splits, names)

    usecols = list({*config.model_features, config.binary_label_col, config.multiclass_label_col})
    df = load_working_frame(config, usecols)
    bundle = DataBundle(model_features=config.model_features)
    for name in names:
        if name not in splits:
            continue
        idx = splits[name]
        sub = df.iloc[idx]
        bundle.partitions[name] = Partition(
            X=sub[config.model_features].reset_index(drop=True),
            y_binary=sub[config.binary_label_col].to_numpy(),
            y_multiclass=sub[config.multiclass_label_col].to_numpy(),
            index=idx,
        )
        LOG.info("loaded partition %-16s n=%d", name, len(idx))
    del df
    gc.collect()
    return bundle


def load_bundle_arrays(
    config: Config, chunksize: int = 1_000_000
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Overflow-safe chunked float32 loader for full 16.94M-row training/eval.

    Clips values to [float32.min, float32.max] BEFORE casting to float32 so
    extreme throughput rates never overflow to +/-inf (preserving NaNs).
    Returns (X_by_part, y_bin_by_part, y_mc_by_part, idx_by_part).
    """
    splits = load_split_indices(config)
    names = [n for n in (*PARTITIONS, "unknown_holdout") if n in splits and len(splits[n]) > 0]
    feats = config.model_features
    n_feat = len(feats)
    f32_min = np.float64(np.finfo(np.float32).min)
    f32_max = np.float64(np.finfo(np.float32).max)

    # Map every row index -> (part_id, local_pos) via compact int8/int32 arrays.
    total_rows = int(config["dataset"]["expected_rows"])
    part_id = np.full(total_rows, -1, dtype=np.int8)
    local_pos = np.empty(total_rows, dtype=np.int32)
    X_out: dict[str, np.ndarray] = {}
    yb_out: dict[str, np.ndarray] = {}
    ym_out: dict[str, np.ndarray] = {}
    idx_out: dict[str, np.ndarray] = {}

    for pid, name in enumerate(names):
        idx = np.asarray(splits[name], dtype=np.int64)
        part_id[idx] = pid
        local_pos[idx] = np.arange(len(idx), dtype=np.int32)
        X_out[name] = np.empty((len(idx), n_feat), dtype=np.float32)
        yb_out[name] = np.empty(len(idx), dtype=np.int8)
        ym_out[name] = np.empty(len(idx), dtype=object)
        idx_out[name] = idx

    usecols = list({*feats, config.binary_label_col, config.multiclass_label_col})
    row_offset = 0
    for chunk in pd.read_csv(config.raw_csv_path(), usecols=usecols, chunksize=chunksize):
        m = len(chunk)
        pids = part_id[row_offset : row_offset + m]
        lpos = local_pos[row_offset : row_offset + m]
        if (pids >= 0).any():
            vals = chunk[feats].to_numpy(dtype=np.float64, copy=False)
            vals = np.clip(vals, f32_min, f32_max)
            vals32 = vals.astype(np.float32, copy=False)
            yb = chunk[config.binary_label_col].to_numpy(dtype=np.int8, copy=False)
            ym = chunk[config.multiclass_label_col].astype(str).to_numpy()
            for pid, name in enumerate(names):
                sel = pids == pid
                if sel.any():
                    dst = lpos[sel]
                    X_out[name][dst] = vals32[sel]
                    yb_out[name][dst] = yb[sel]
                    ym_out[name][dst] = ym[sel]
        row_offset += m
        LOG.info("streamed %d / %d rows", row_offset, total_rows)

    return X_out, yb_out, ym_out, idx_out
