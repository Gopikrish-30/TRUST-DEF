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
    n_excluded = len(s["excluded_overlap"])
    n_unknown = len(s["unknown_holdout"])
    # Strict conservation under Approach A overlap-free splitting:
    assert n_assigned + n_excluded == n_known
    assert n_assigned + n_excluded + n_unknown == len(synthetic_df)


def test_zero_unknown_to_known_host_pair_overlap(config, synthetic_df):
    s = make_splits(config, df=synthetic_df)
    ov = audit_host_pair_overlap_wrapper(synthetic_df, s, config.group_key_features)
    assert ov["known_partitions_host_pair_isolated"] is True
    assert ov["known_partition_pairwise_pair_overlap"] == {}
    assert ov["unknown_overlap_with_known_pairs"] == 0
    assert ov["unknown_overlap_with_known_flows"] == 0


def test_mixed_known_unknown_host_pair_excludes_known_keeps_unknown(config, synthetic_df):
    # Force host pair 999|999 to contain both Benign (known) and dos (held-out).
    df = synthetic_df.iloc[:200].copy().reset_index(drop=True)
    df.loc[:9, "IPV4_SRC_ADDR"] = 999
    df.loc[:9, "IPV4_DST_ADDR"] = 999
    df.loc[:4, config.multiclass_label_col] = config.benign_class_name
    df.loc[5:9, config.multiclass_label_col] = "dos"
    # Ensure other rows do not use pair 999|999
    df.loc[10:, "IPV4_SRC_ADDR"] = np.arange(10, 200)
    df.loc[10:, "IPV4_DST_ADDR"] = 1

    s = make_splits(config, df=df)
    assert set(range(5, 10)).issubset(set(s["unknown_holdout"].tolist()))
    assert set(range(0, 5)).issubset(set(s["excluded_overlap"].tolist()))
    for part in PARTITIONS:
        assert not (set(range(0, 10)) & set(s[part].tolist()))
    ex = s["exclusion_summary"]
    assert ex["n_excluded_known_flows"] >= 5
    assert ex["excluded_class_distribution"][config.benign_class_name]["count"] >= 5


def test_no_duplicate_row_indices_and_different_seed_varies_splits(config, synthetic_df):
    import copy
    from trust_def.config_loader import Config
    s42 = make_splits(config, df=synthetic_df)
    all_idx = np.concatenate([s42[p] for p in (*PARTITIONS, "unknown_holdout", "excluded_overlap")])
    assert len(all_idx) == len(np.unique(all_idx)) == len(synthetic_df)

    d_other = copy.deepcopy(config.raw)
    d_other["seeds"]["primary"] = 13
    cfg13 = Config(d_other, source_path=config.source_path)
    s13 = make_splits(cfg13, df=synthetic_df)
    assert not np.array_equal(s42["test"], s13["test"])
    assert s13["host_pair_audit"]["unknown_overlap_with_known_pairs"] == 0


def test_small_and_single_group_edge_cases(config, synthetic_df):
    df = synthetic_df.iloc[:10].copy().reset_index(drop=True)
    df["IPV4_SRC_ADDR"] = 777
    df["IPV4_DST_ADDR"] = 888
    df[config.multiclass_label_col] = config.benign_class_name
    s = make_splits(config, df=df)
    assert sum(len(s[p]) for p in PARTITIONS) == 10
    assert s["host_pair_audit"]["known_partitions_host_pair_isolated"] is True

    # All rows share one host pair with 1 held-out row -> known_idx becomes empty cleanly
    df.loc[0, config.multiclass_label_col] = "dos"
    s2 = make_splits(config, df=df)
    assert sum(len(s2[p]) for p in PARTITIONS) == 0
    assert len(s2["excluded_overlap"]) == 9
    assert len(s2["unknown_holdout"]) == 1


def test_corrupted_split_manifest_detected_by_overlap_audit(config, synthetic_df):
    from trust_def.splitting import audit_host_pair_overlap
    s = make_splits(config, df=synthetic_df)
    corrupted = dict(s)
    # Deliberately inject an unknown-holdout host pair's excluded row back into test
    if len(s["excluded_overlap"]) > 0:
        corrupted["test"] = np.concatenate([s["test"], s["excluded_overlap"][:1]])
    else:
        corrupted["test"] = np.concatenate([s["test"], s["train"][:1]])
    ov = audit_host_pair_overlap(synthetic_df, corrupted, config.group_key_features)
    assert (ov["unknown_overlap_with_known_pairs"] > 0) or (not ov["known_partitions_host_pair_isolated"])


def audit_host_pair_overlap_wrapper(df, s, gcols):
    from trust_def.splitting import audit_host_pair_overlap
    return audit_host_pair_overlap(df, s, gcols)
