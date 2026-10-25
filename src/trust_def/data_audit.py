"""Phase 2 — dataset audit.

Produces a provenance + quality report WITHOUT loading the whole 16.9M-row
file into memory as float64. Uses chunked streaming for the heavy aggregates.

Checks:
  * file hash + size (provenance)
  * schema: expected 43 features + 2 label columns present
  * row count vs expected
  * missing / infinite values per column
  * exact duplicate rows
  * class distribution (binary + multiclass) vs official counts
  * leakage signals: features correlated with the label (flagged, not dropped here)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config_loader import Config
from .io import file_size_bytes, read_csv_chunks, sha256_file
from .utils import get_logger, library_versions, write_json

LOG = get_logger("trust_def.audit")


def audit(config: Config, chunk_size: int = 1_000_000) -> dict[str, Any]:
    csv_path = config.raw_csv_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {csv_path}. Download NF-ToN-IoT-v2 and place it there, "
            "or update dataset.raw_csv in the config."
        )

    LOG.info("Auditing %s", csv_path)
    report: dict[str, Any] = {
        "dataset": config["dataset"]["name"],
        "file": {
            "path": str(csv_path),
            "size_bytes": file_size_bytes(csv_path),
            "size_gb": round(file_size_bytes(csv_path) / 1e9, 4),
            "sha256": sha256_file(csv_path),
        },
        "library_versions": library_versions(),
    }

    bin_col = config.binary_label_col
    mc_col = config.multiclass_label_col

    # --- streaming aggregation --------------------------------------------
    n_rows = 0
    n_duplicates = 0
    seen_hashes: set[int] = set()
    missing: dict[str, int] = {}
    infinite: dict[str, int] = {}
    binary_counts: dict[Any, int] = {}
    multiclass_counts: dict[Any, int] = {}
    columns_seen: list[str] | None = None
    # Leakage correlation is computed on a bounded reservoir sample to avoid
    # float64 overflow on huge-magnitude NetFlow features (bytes/throughput).
    sample_cap = 200_000
    sample_rows: list[np.ndarray] = []
    sample_y: list[np.ndarray] = []
    rng = np.random.default_rng(0)
    corr_feature_cols: list[str] | None = None

    for chunk in read_csv_chunks(csv_path, chunk_size=chunk_size):
        if columns_seen is None:
            columns_seen = list(chunk.columns)
        n_rows += len(chunk)

        # missing / infinite
        for col in chunk.columns:
            na = int(chunk[col].isna().sum())
            if na:
                missing[col] = missing.get(col, 0) + na
            if pd.api.types.is_numeric_dtype(chunk[col]):
                inf = int(np.isinf(chunk[col].to_numpy(dtype="float64", na_value=0)).sum())
                if inf:
                    infinite[col] = infinite.get(col, 0) + inf

        # duplicate detection via row hashing (exact)
        row_hashes = pd.util.hash_pandas_object(chunk, index=False)
        for hv in row_hashes.to_numpy():
            if hv in seen_hashes:
                n_duplicates += 1
            else:
                seen_hashes.add(hv)

        # class counts
        if bin_col in chunk.columns:
            for k, v in chunk[bin_col].value_counts().items():
                binary_counts[k] = binary_counts.get(k, 0) + int(v)
        if mc_col in chunk.columns:
            for k, v in chunk[mc_col].value_counts().items():
                multiclass_counts[k] = multiclass_counts.get(k, 0) + int(v)

        # collect a bounded random sample for leakage correlation
        if bin_col in chunk.columns and len(sample_rows) * chunk_size < sample_cap * 4:
            if corr_feature_cols is None:
                corr_feature_cols = [
                    c for c in config.all_features
                    if c in chunk.columns and pd.api.types.is_numeric_dtype(chunk[c])
                ]
            take = min(len(chunk), max(1, sample_cap // 100))
            sel = rng.choice(len(chunk), size=take, replace=False)
            sample_rows.append(chunk.iloc[sel][corr_feature_cols].to_numpy(dtype="float64"))
            sample_y.append(chunk.iloc[sel][bin_col].to_numpy(dtype="float64"))

    # --- schema checks ----------------------------------------------------
    expected_cols = set(config.all_features) | {bin_col, mc_col}
    present = set(columns_seen or [])
    report["schema"] = {
        "columns_found": columns_seen,
        "n_columns": len(columns_seen or []),
        "expected_features": config.all_features,
        "missing_expected_columns": sorted(expected_cols - present),
        "unexpected_columns": sorted(present - expected_cols),
    }

    # --- row count --------------------------------------------------------
    expected_rows = config["dataset"].get("expected_rows")
    report["rows"] = {
        "observed": n_rows,
        "expected": expected_rows,
        "matches_expected": (expected_rows is None or n_rows == expected_rows),
    }

    # --- quality ----------------------------------------------------------
    report["quality"] = {
        "missing_values": missing,
        "infinite_values": infinite,
        "exact_duplicate_rows": n_duplicates,
        "duplicate_fraction": round(n_duplicates / n_rows, 6) if n_rows else 0.0,
    }

    # --- class distribution ----------------------------------------------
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

    # --- leakage correlation (computed on the bounded sample) ------------
    corr: dict[str, float] = {}
    corr_sample_size = 0
    if sample_rows:
        X = np.vstack(sample_rows)
        y = np.concatenate(sample_y)
        corr_sample_size = int(len(y))
        numeric_feats = corr_feature_cols or []
        # Clip extreme magnitudes to keep corrcoef numerically stable.
        with np.errstate(over="ignore", invalid="ignore"):
            Xc = np.clip(X, -1e12, 1e12)
            ystd = y.std()
            for j, col in enumerate(numeric_feats[: X.shape[1]]):
                xcol = Xc[:, j]
                xstd = xcol.std()
                if xstd <= 0 or ystd <= 0:
                    continue
                r = float(np.corrcoef(xcol, y)[0, 1])
                if np.isfinite(r):
                    corr[col] = round(r, 4)
    # Flag highly correlated (|r| > 0.9) features as potential leakage.
    flagged = {c: r for c, r in corr.items() if abs(r) > 0.9}
    report["leakage"] = {
        "correlation_sample_size": corr_sample_size,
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
        "rows=%s duplicates=%s flagged_leakage=%s",
        report["rows"]["observed"],
        report["quality"]["exact_duplicate_rows"],
        list(report["leakage"]["high_correlation_flagged"].keys()),
    )
    return out
