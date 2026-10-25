"""Data IO: memory-efficient loading, float downcast, CSV->Parquet.

Designed for a 16 GB machine: float32 downcast and optional chunked reads so
the 16.9M-row NF-ToN-IoT-v2 CSV never needs a float64 full copy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (for dataset provenance)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def file_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size


def downcast_numeric(df: pd.DataFrame, float_dtype: str = "float32") -> pd.DataFrame:
    """Downcast float/int columns to save memory. Modifies a copy.

    Overflow-safe: values exceeding the target float range (e.g. bytes/sec rates
    for near-zero-duration flows can exceed float32 max ~3.4e38) are clipped to the
    target dtype's finite limits BEFORE casting, so the cast never yields +/-inf.
    """
    out = df.copy()
    float_cols = out.select_dtypes(include=["float64", "float32"]).columns
    if len(float_cols):
        finfo = np.finfo(np.dtype(float_dtype))
        lo, hi = float(finfo.min), float(finfo.max)
        # clip in the original (wider) dtype, then cast
        out[float_cols] = out[float_cols].clip(lower=lo, upper=hi).astype(float_dtype)
    int_cols = out.select_dtypes(include=["int64"]).columns
    for c in int_cols:
        out[c] = pd.to_numeric(out[c], downcast="integer")
    return out


def read_csv_chunks(
    path: str | Path, chunk_size: int = 1_000_000, **kwargs
) -> Iterator[pd.DataFrame]:
    """Yield CSV chunks for streaming aggregation (audit of huge files)."""
    for chunk in pd.read_csv(path, chunksize=chunk_size, **kwargs):
        yield chunk


def read_csv(
    path: str | Path,
    usecols: list[str] | None = None,
    float_dtype: str = "float32",
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a CSV into memory with numeric downcast applied."""
    if nrows is None:
        try:
            import pyarrow.csv as pv
            opts = pv.ConvertOptions(include_columns=usecols) if usecols else None
            tbl = pv.read_csv(str(path), convert_options=opts)
            df = tbl.to_pandas(self_destruct=True)
            return downcast_numeric(df, float_dtype=float_dtype)
        except Exception:
            pass
    df = pd.read_csv(path, usecols=usecols, nrows=nrows)
    return downcast_numeric(df, float_dtype=float_dtype)


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_parquet(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
