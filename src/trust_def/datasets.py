"""Materialise train/calibration/validation/test/holdout partitions.

Reads the saved split indices and slices the raw CSV into in-memory frames.
Keeps only the columns needed (model features + labels + group keys) to respect
the 16 GB budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import load_npz, read_csv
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
    """Deterministic working-set row positions into the full CSV.

    Returns None when no dev subsample is configured (use all rows). Otherwise
    returns a sorted array of absolute row positions, stratified by the multiclass
    label so every class is represented. Both the splitter and the data loader call
    this so they operate on the IDENTICAL working set — split indices are positions
    WITHIN this working set.
    """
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

    # Proportional allocation per class, with at least 1 per present class.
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
    """Load the working frame (full or deterministic stratified subsample).

    The returned frame's positional index (0..N-1) is the coordinate system for
    split indices. Always built from the same subsample positions.
    """
    positions = subsample_row_positions(config)
    if positions is None:
        df = read_csv(config.raw_csv_path(), usecols=usecols)
    else:
        df = read_csv(config.raw_csv_path(), usecols=usecols)
        df = df.iloc[positions].reset_index(drop=True)
    return df


def load_bundle(config: Config) -> DataBundle:
    splits = load_split_indices(config)
    usecols = list(
        {*config.model_features, config.binary_label_col, config.multiclass_label_col}
    )
    df = load_working_frame(config, usecols)

    bundle = DataBundle(model_features=config.model_features)
    names = list(PARTITIONS) + ["unknown_holdout"]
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
    import gc
    gc.collect()
    return bundle
