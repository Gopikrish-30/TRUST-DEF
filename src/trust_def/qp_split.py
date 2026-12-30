"""Quota-Preserving Zero-Overlap Bipartite Host-Pair Splitting (QP-ZOP).

Addresses the rare-class test-starvation failure of unstratified random host-pair
allocation (Approach A) while preserving *strict* zero host-pair overlap between
known partitions (train/cal/val/test) and held-out unseen attack families.

Method:
  1. Quarantine all known rows sharing any host pair with held-out families H.
  2. Audit per-class *independent pair feasibility*: a class with n_pairs < |P|
     (e.g., < 4 isolated pairs) is provably infeasible to populate in all splits
     under any pair-disjoint partition and is explicitly flagged.
  3. Phase A (Rare-first hard quota allocation): allocate pairs touching the rarest
     feasible classes first to minimize max relative split deficit, guaranteeing
     non-zero support across train/cal/val/test whenever feasible.
  4. Phase B (Balanced LPT allocation): assign remaining pairs in descending row
     count order minimizing a combined per-class + total-row squared relative
     deviation objective.
  5. Verify exact pair-disjointness across all partitions and exact row conservation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class QPZOPResult:
    partition: np.ndarray  # int8: 0=train, 1=cal, 2=val, 3=test, 4=unknown_holdout, 5=excluded_overlap
    stats: dict[str, Any]


PART_NAMES = ("train", "calibration", "validation", "test", "unknown_holdout", "excluded_overlap")


def qp_zop_split(
    pairs: np.ndarray,
    labels: np.ndarray,
    holdout_classes: set[str] | list[str] | tuple[str, ...],
    fractions: tuple[float, float, float, float] = (0.60, 0.15, 0.10, 0.15),
    row_balance_weight: float = 2.0,
    pair_balance_weight: float = 1.0,
    seed: int = 42,
) -> QPZOPResult:
    """Compute a deterministic quota-preserving zero-overlap host-pair split."""
    holdout = set(str(c) for c in holdout_classes)
    y_s = np.asarray(labels).astype(str)
    p_s = np.asarray(pairs)
    n_total = len(y_s)
    frac = np.asarray(fractions, dtype=np.float64)
    if not np.isclose(frac.sum(), 1.0):
        raise ValueError(f"fractions must sum to 1.0, got {frac.sum()}")
    n_parts = len(frac)

    # 1. Strict zero-overlap quarantine against holdout host pairs.
    is_unk = np.isin(y_s, list(holdout))
    unk_pairs = set(np.unique(p_s[is_unk]).tolist())
    in_unk_pair = np.fromiter((pk in unk_pairs for pk in p_s), dtype=bool, count=n_total)
    is_excl = (~is_unk) & in_unk_pair
    is_known = (~is_unk) & (~in_unk_pair)

    known_idx = np.where(is_known)[0]
    p_kn = p_s[known_idx]
    y_kn = y_s[known_idx]

    uniq_pairs, pair_inv = np.unique(p_kn, return_inverse=True)
    uniq_classes, cls_inv = np.unique(y_kn, return_inverse=True)
    n_pairs = len(uniq_pairs)
    n_cls = len(uniq_classes)

    # Compact pair -> list of (class_idx, count) for fast sparse updates.
    pair_sizes = np.bincount(pair_inv, minlength=n_pairs).astype(np.float64)
    # Build CSR-style adjacency via sorted composite key (pair_inv * n_cls + cls_inv).
    flat_key = pair_inv.astype(np.int64) * n_cls + cls_inv.astype(np.int64)
    uniq_keys, key_counts = np.unique(flat_key, return_counts=True)
    key_pair = uniq_keys // n_cls
    key_cls = uniq_keys % n_cls

    pair_items: list[list[tuple[int, int]]] = [[] for _ in range(n_pairs)]
    cls_pairs: list[list[int]] = [[] for _ in range(n_cls)]
    cls_totals = np.zeros(n_cls, dtype=np.float64)
    for gp, gc, cnt in zip(key_pair.tolist(), key_cls.tolist(), key_counts.tolist()):
        pair_items[gp].append((gc, cnt))
        cls_pairs[gc].append(gp)
        cls_totals[gc] += cnt

    total_known_rows = float(len(known_idx))
    target_cls = np.outer(frac, cls_totals)  # [P, K]
    target_rows = frac * total_known_rows    # [P]
    target_pairs = frac * float(n_pairs)     # [P]

    # 2. Independent-pair feasibility audit.
    feasibility: dict[str, Any] = {}
    for ci, cname in enumerate(uniq_classes.tolist()):
        np_c = len(cls_pairs[ci])
        feasibility[cname] = {
            "rows": int(cls_totals[ci]),
            "isolated_pairs": int(np_c),
            "feasible_all_splits": bool(np_c >= n_parts),
        }

    # 3. Deterministic tie-breaking permutation.
    rng = np.random.default_rng(seed)
    pair_tie = rng.random(n_pairs)
    pair_assign = np.full(n_pairs, -1, dtype=np.int8)
    cur_cls = np.zeros((n_parts, n_cls), dtype=np.float64)
    cur_rows = np.zeros(n_parts, dtype=np.float64)
    cur_pairs = np.zeros(n_parts, dtype=np.float64)
    cur_cls_pairs = np.zeros((n_parts, n_cls), dtype=np.int64)

    def _assign(gp: int, part: int) -> None:
        pair_assign[gp] = part
        cur_rows[part] += pair_sizes[gp]
        cur_pairs[part] += 1.0
        for gc, cnt in pair_items[gp]:
            cur_cls[part, gc] += cnt
            cur_cls_pairs[part, gc] += 1

    # Helper: incremental squared relative deviation cost for placing pair gp into part p.
    def _delta_cost(gp: int, part: int) -> float:
        delta = 0.0
        for gc, cnt in pair_items[gp]:
            denom = max(target_cls[part, gc], 1.0)
            old_r = (cur_cls[part, gc] - target_cls[part, gc]) / denom
            new_r = (cur_cls[part, gc] + cnt - target_cls[part, gc]) / denom
            delta += (new_r * new_r - old_r * old_r)
        r_den = max(target_rows[part], 1.0)
        old_tot = (cur_rows[part] - target_rows[part]) / r_den
        new_tot = (cur_rows[part] + pair_sizes[gp] - target_rows[part]) / r_den
        delta += row_balance_weight * (new_tot * new_tot - old_tot * old_tot)
        p_den = max(target_pairs[part], 1.0)
        old_p = (cur_pairs[part] - target_pairs[part]) / p_den
        new_p = (cur_pairs[part] + 1.0 - target_pairs[part]) / p_den
        delta += pair_balance_weight * (new_p * new_p - old_p * old_p)
        return delta

    # Phase A: Rare-first quota coverage — assign LARGEST pair to train (largest frac) first,
    # then cover remaining empty splits so train retains majority row support AND every split is non-empty.
    cls_order = sorted(range(n_cls), key=lambda ci: (len(cls_pairs[ci]), cls_totals[ci], uniq_classes[ci]))
    for ci in cls_order:
        unassigned = [gp for gp in cls_pairs[ci] if pair_assign[gp] == -1]
        if not unassigned:
            continue
        unassigned.sort(key=lambda gp: (-dict(pair_items[gp])[ci], pair_tie[gp]))
        for gp in unassigned:
            empty_parts = [p for p in range(n_parts) if cur_cls_pairs[p, ci] == 0]
            if not empty_parts:
                break
            # Largest pair goes to largest-fraction empty split (train first!).
            best_p = min(empty_parts, key=lambda p: (-frac[p], p))
            _assign(gp, best_p)

        # Allocate remaining pairs of rare/medium classes (<= 200 pairs) proportionally by row quota.
        if len(cls_pairs[ci]) <= 200:
            rem = [gp for gp in cls_pairs[ci] if pair_assign[gp] == -1]
            rem.sort(key=lambda gp: (-dict(pair_items[gp])[ci], pair_tie[gp]))
            for gp in rem:
                best_p = min(range(n_parts), key=lambda p: _delta_cost(gp, p))
                _assign(gp, best_p)

    # Phase B: Balanced LPT assignment of remaining pairs (largest total flow count first).
    rem_all = np.where(pair_assign == -1)[0].tolist()
    rem_all.sort(key=lambda gp: (-pair_sizes[gp], pair_tie[gp]))
    for gp in rem_all:
        best_p = min(range(n_parts), key=lambda p: _delta_cost(gp, p))
        _assign(gp, best_p)

    # Materialize row-level partition vector.
    part_vec = np.full(n_total, -1, dtype=np.int8)
    part_vec[is_unk] = 4
    part_vec[is_excl] = 5
    part_vec[known_idx] = pair_assign[pair_inv]
    if (part_vec < 0).any():
        raise RuntimeError("Row conservation invariant violated!")

    # 4. Exact zero-overlap verification.
    sets = [set(np.unique(p_s[part_vec == pi]).tolist()) for pi in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            if sets[i] & sets[j]:
                raise RuntimeError(f"Host-pair overlap detected between {PART_NAMES[i]} and {PART_NAMES[j]}")

    # Build per-class split support table.
    per_class_support: dict[str, dict[str, int]] = {}
    for ci, cname in enumerate(uniq_classes.tolist()):
        per_class_support[cname] = {
            PART_NAMES[pi]: int(cur_cls[pi, ci]) for pi in range(n_parts)
        }
        per_class_support[cname]["pair_counts"] = {
            PART_NAMES[pi]: int(cur_cls_pairs[pi, ci]) for pi in range(n_parts)
        }

    stats = {
        "method": "QP-ZOP (Quota-Preserving Zero-Overlap Bipartite Host-Pair Split)",
        "total_rows": int(n_total),
        "known_isolated_rows": int(len(known_idx)),
        "excluded_overlap_rows": int(is_excl.sum()),
        "unknown_holdout_rows": int(is_unk.sum()),
        "isolated_known_pairs": int(n_pairs),
        "holdout_pairs": int(len(unk_pairs)),
        "zero_overlap_verified": True,
        "partition_rows": {PART_NAMES[pi]: int((part_vec == pi).sum()) for pi in range(6)},
        "partition_pairs": {PART_NAMES[pi]: int(len(sets[pi])) for pi in range(5)},
        "feasibility": feasibility,
        "per_class_support": per_class_support,
        "seed": int(seed),
    }
    return QPZOPResult(partition=part_vec, stats=stats)
