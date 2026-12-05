"""Phase 2 — dataset audit.

Produces a provenance + quality report WITHOUT loading the whole 16.9M-row
file into memory as float64. Uses chunked streaming for the heavy aggregates
and a bounded uniform priority-reservoir sample across ALL chunks for leakage
correlation estimation.

Checks:
  * file hash + size (provenance)
  * schema: expected 43 features + 2 label columns present
  * row count vs expected
  * missing / infinite values per column
  * exact duplicate rows (row-hash streaming check)
  * class distribution (binary + multiclass) vs official counts
  * bounded uniform sample label correlation (flagged, not exhaustive proof)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import file_size_bytes, read_csv_chunks, sha256_file
from .utils import get_logger, library_versions, write_json

LOG = get_logger("trust_def.audit")


def audit(
    config: Config,
    chunk_size: int = 1_000_000,
    sample_cap: int = 200_000,
    sample_seed: int = 0,
) -> dict[str, Any]:
    csv_path = config.raw_csv_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {csv_path}. Download NF-ToN-IoT-v2 and place it there, "
            "or update dataset.raw_csv in the config."
        )
    if sample_cap < 0:
        raise ValueError(f"sample_cap must be non-negative, got {sample_cap}")

    LOG.info("Auditing %s (sample_cap=%d, sample_seed=%d)", csv_path, sample_cap, sample_seed)
    fsize = file_size_bytes(csv_path)
    report: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "file": {
            "path": str(csv_path),
            "size_bytes": fsize,
            "size_gb": round(fsize / 1e9, 4),
            "sha256": sha256_file(csv_path),
        },
        "library_versions": library_versions(),
    }

    bin_col = config.binary_label_col
    mc_col = config.multiclass_label_col

    n_rows = 0
    n_chunks = 0
    n_duplicates = 0
    seen_hashes: set[int] = set()
    missing: dict[str, int] = {}
    infinite: dict[str, int] = {}
    binary_counts: dict[Any, int] = {}
    multiclass_counts: dict[Any, int] = {}
    columns_seen: list[str] | None = None

    # Uniform streaming priority reservoir (each row gets u ~ U(0,1); smallest k kept).
    rng = np.random.default_rng(sample_seed)
    corr_feature_cols: list[str] | None = None
    res_keys = np.empty(0, dtype=np.float64)
    res_chunk_ids = np.empty(0, dtype=np.int64)
    res_X: np.ndarray | None = None
    res_y = np.empty(0, dtype=np.float64)

    for chunk in read_csv_chunks(csv_path, chunk_size=chunk_size):
        if columns_seen is None:
            columns_seen = list(chunk.columns)
        m = len(chunk)
        if m == 0:
            continue
        chunk_id = n_chunks
        n_chunks += 1
        n_rows += m

        for col in chunk.columns:
            na = int(chunk[col].isna().sum())
            if na:
                missing[col] = missing.get(col, 0) + na
            if pd.api.types.is_numeric_dtype(chunk[col]):
                inf = int(np.isinf(chunk[col].to_numpy(dtype="float64", na_value=0)).sum())
                if inf:
                    infinite[col] = infinite.get(col, 0) + inf

        row_hashes = pd.util.hash_pandas_object(chunk, index=False)
        for hv in row_hashes.to_numpy():
            if hv in seen_hashes:
                n_duplicates += 1
            else:
                seen_hashes.add(hv)

        if bin_col in chunk.columns:
            for k, v in chunk[bin_col].value_counts().items():
                binary_counts[k] = binary_counts.get(k, 0) + int(v)
        if mc_col in chunk.columns:
            for k, v in chunk[mc_col].value_counts().items():
                multiclass_counts[k] = multiclass_counts.get(k, 0) + int(v)

        if sample_cap > 0 and bin_col in chunk.columns:
            if corr_feature_cols is None:
                corr_feature_cols = [
                    c for c in config.all_features
                    if c in chunk.columns and pd.api.types.is_numeric_dtype(chunk[c])
                ]
            if corr_feature_cols:
                chunk_keys = rng.random(m)
                n_res = len(res_keys)
                if n_res + m <= sample_cap:
                    new_X = chunk[corr_feature_cols].to_numpy(dtype="float64")
                    new_y = chunk[bin_col].to_numpy(dtype="float64")
                    res_keys = np.concatenate([res_keys, chunk_keys])
                    res_chunk_ids = np.concatenate([res_chunk_ids, np.full(m, chunk_id, dtype=np.int64)])
                    res_X = new_X if res_X is None else np.vstack([res_X, new_X])
                    res_y = np.concatenate([res_y, new_y])
                else:
                    combined_keys = np.concatenate([res_keys, chunk_keys])
                    keep_idx = np.argpartition(combined_keys, sample_cap - 1)[:sample_cap]
                    old_mask = keep_idx < n_res
                    old_keep = keep_idx[old_mask]
                    new_keep = keep_idx[~old_mask] - n_res

                    res_keys = np.concatenate([res_keys[old_keep], chunk_keys[new_keep]])
                    kept_chunks_old = res_chunk_ids[old_keep]
                    kept_chunks_new = np.full(len(new_keep), chunk_id, dtype=np.int64)
                    res_chunk_ids = np.concatenate([kept_chunks_old, kept_chunks_new])

                    if len(new_keep) > 0:
                        new_sub = chunk.iloc[new_keep]
                        add_X = new_sub[corr_feature_cols].to_numpy(dtype="float64")
                        add_y = new_sub[bin_col].to_numpy(dtype="float64")
                        old_X = res_X[old_keep] if res_X is not None and len(old_keep) > 0 else None
                        res_X = add_X if old_X is None else np.vstack([old_X, add_X])
                        res_y = np.concatenate([res_y[old_keep], add_y])
                    elif res_X is not None:
                        res_X = res_X[old_keep]
                        res_y = res_y[old_keep]

    expected_cols = set(config.all_features) | {bin_col, mc_col}
    present = set(columns_seen or [])
    report["schema"] = {
        "columns_found": columns_seen,
        "n_columns": len(columns_seen or []),
        "expected_features": config.all_features,
        "missing_expected_columns": sorted(expected_cols - present),
        "unexpected_columns": sorted(present - expected_cols),
    }

    expected_rows = config["dataset"].get("expected_rows")
    report["rows"] = {
        "observed": n_rows,
        "expected": expected_rows,
        "matches_expected": (expected_rows is None or n_rows == expected_rows),
    }

    report["quality"] = {
        "missing_values": missing,
        "infinite_values": infinite,
        "exact_duplicate_rows": n_duplicates,
        "duplicate_fraction": round(n_duplicates / n_rows, 6) if n_rows else 0.0,
    }

    report["class_distribution"] = {
        "binary": {str(k): v for k, v in sorted(binary_counts.items())},
        "multiclass": {str(k): v for k, v in sorted(multiclass_counts.items())},
    }
    official = config["dataset"].get("classes", {})
    if official:
        mismatches = {
            k: {"observed": multiclass_counts.get(k, 0), "official": v}
            for k, v in official.items()
            if multiclass_counts.get(k, 0) != v
        }
        report["class_distribution"]["official_mismatches"] = mismatches

    corr: dict[str, float] = {}
    corr_sample_size = int(len(res_y))
    if res_X is not None and corr_sample_size > 0:
        numeric_feats = corr_feature_cols or []
        with np.errstate(over="ignore", invalid="ignore"):
            Xc = np.clip(res_X, -1e12, 1e12)
            ystd = res_y.std()
            for j, col in enumerate(numeric_feats[: res_X.shape[1]]):
                xcol = Xc[:, j]
                xstd = xcol.std()
                if xstd <= 0 or ystd <= 0:
                    continue
                r = float(np.corrcoef(xcol, res_y)[0, 1])
                if np.isfinite(r):
                    corr[col] = round(r, 4)

    flagged = {c: r for c, r in corr.items() if abs(r) > 0.9}
    report["leakage"] = {
        "sampling_method": "uniform_priority_reservoir",
        "correlation_sample_cap": int(sample_cap),
        "correlation_sample_seed": int(sample_seed),
        "correlation_sample_size": corr_sample_size,
        "n_chunks_processed": int(n_chunks),
        "n_chunks_represented_in_sample": int(len(np.unique(res_chunk_ids))) if corr_sample_size > 0 else 0,
        "audit_scope_note": (
            "Streaming row counts, missing/inf checks, and row-hash duplicates scan 100% of rows; "
            "label correlations use a bounded uniform sample and are not an exhaustive correlation proof."
        ),
        "label_correlation": dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))),
        "high_correlation_flagged": flagged,
        "dropped_identifiers": config.identifier_features,
        "dropped_leakage_features": config.leakage_features,
        "model_features": config.model_features,
    }

    return report


def run(config: Config) -> Path:
    report = audit(config)
    out = config.path("manifests_dir") / f"audit_{config['dataset']['name']}.json"
    write_json(report, out)
    LOG.info("Audit report written to %s", out)
    LOG.info(
        "rows=%s duplicates=%s sample=%s chunks=%s/%s flagged_leakage=%s",
        report["rows"]["observed"],
        report["quality"]["exact_duplicate_rows"],
        report["leakage"]["correlation_sample_size"],
        report["leakage"]["n_chunks_represented_in_sample"],
        report["leakage"]["n_chunks_processed"],
        list(report["leakage"]["high_correlation_flagged"].keys()),
    )
    return out
