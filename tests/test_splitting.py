"""Leakage-safety and determinism tests for splitting."""
from __future__ import annotations

import numpy as np

from trust_def.splitting import PARTITIONS, make_splits


def test_splits_are_deterministic(config, synthetic_df):
    s1 = make_splits(config, df=synthetic_df)
    s2 = make_splits(config, df=synthetic_df)
    for part in PARTITIONS + ("unknown_holdout",):
        assert np.array_equal(s1[part], s2[part])


def test_partitions_are_disjoint(config, synthetic_df):
    s = make_splits(config, df=synthetic_df)
    seen = set()
    for part in PARTITIONS:
        idx = set(s[part].tolist())
        assert not (seen & idx), f"{part} overlaps a previous partition"
        seen |= idx


def test_unknown_holdout_contains_only_held_out_classes(config, synthetic_df):
    s = make_splits(config, df=synthetic_df)
    held = set(config["unknown_attack"]["held_out_classes"])
    mc = synthetic_df[config.multiclass_label_col].to_numpy()
    holdout_classes = set(mc[s["unknown_holdout"]].tolist())
    assert holdout_classes.issubset(held)


def test_held_out_classes_absent_from_known_partitions(config, synthetic_df):
    """Core leakage guarantee: held-out attacks never appear in train/cal/val/test."""
    s = make_splits(config, df=synthetic_df)
    held = set(config["unknown_attack"]["held_out_classes"])
    mc = synthetic_df[config.multiclass_label_col].to_numpy()
    for part in PARTITIONS:
        present = set(mc[s[part]].tolist())
        assert not (present & held), f"held-out class leaked into {part}"


def test_grouped_split_no_host_pair_straddles_partitions(config, synthetic_df):
    """Grouped strategy: a (src,dst) host pair must live in exactly one partition."""
    assert config["split"]["strategy"] == "grouped"
    s = make_splits(config, df=synthetic_df)
    gcols = config.group_key_features
    key = synthetic_df[gcols].astype(str).agg("|".join, axis=1).to_numpy()
    group_to_part: dict[str, str] = {}
    for part in PARTITIONS:
        for g in set(key[s[part]].tolist()):
            assert g not in group_to_part, f"group {g} in both {group_to_part[g]} and {part}"
            group_to_part[g] = part


def test_all_known_rows_assigned(config, synthetic_df):
    s = make_splits(config, df=synthetic_df)
    held = set(config["unknown_attack"]["held_out_classes"])
    mc = synthetic_df[config.multiclass_label_col].to_numpy()
    n_known = int((~np.isin(mc, list(held))).sum())
    n_assigned = sum(len(s[p]) for p in PARTITIONS)
    assert n_assigned == n_known
