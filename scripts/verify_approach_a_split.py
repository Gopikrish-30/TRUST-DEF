"""Rebuild Stage 3 Approach A split from raw CSV and verify against Table 4."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from trust_def.config_loader import Config
from trust_def.io import save_npz
from trust_def.splitting import PARTITIONS, make_splits, partition_stats
from trust_def.utils import write_json

EXPECTED_COUNTS = {
    "train": 6_635_735,
    "calibration": 480_567,
    "validation": 1_669_076,
    "test": 1_214_730,
    "unknown_holdout": 1_397_074,
    "excluded_overlap": 5_543_314,
}
EXPECTED_TEST_CLASSES = {
    "Benign": 733_601,
    "scanning": 392_337,
    "ddos": 80_921,
    "password": 7_798,
    "mitm": 65,
    "xss": 6,
    "backdoor": 2,
    "ransomware": 0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = Config.load("configs/neurocomputing_v2.yaml")
    usecols = list({cfg.multiclass_label_col, cfg.binary_label_col, *cfg.group_key_features})
    print("Loading minimal key/label columns from NF-ToN-IoT-v2.csv ...")
    df = pd.read_csv(cfg.raw_csv_path(), usecols=usecols)
    print(f"Loaded {len(df):,} rows.")

    splits = make_splits(cfg, df=df)
    stats = partition_stats(cfg, splits, df)

    print("\n=== Partition Count Verification vs. PDF Table 4 ===")
    all_exact = True
    for part in (*PARTITIONS, "unknown_holdout", "excluded_overlap"):
        got = stats[part]["n"]
        exp = EXPECTED_COUNTS[part]
        ok = got == exp
        all_exact &= ok
        print(f"  {part:<18} got={got:>10,}  exp={exp:>10,}  {'EXACT MATCH' if ok else 'DIFF'}")

    print("\n=== Test Per-Class Verification vs. PDF Table 6 ===")
    got_cls = stats["test"]["class_counts"]
    for cls, exp in EXPECTED_TEST_CLASSES.items():
        got = int(got_cls.get(cls, 0))
        ok = got == exp
        all_exact &= ok
        print(f"  {cls:<12} got={got:>8,}  exp={exp:>8,}  {'EXACT MATCH' if ok else 'DIFF'}")

    # Save split manifest only after reporting.
    mdir = cfg.path("manifests_dir")
    npz_path = mdir / f"splits_{cfg['dataset']['name']}.npz"
    save_npz(npz_path, **{k: v for k, v in splits.items() if isinstance(v, np.ndarray)})
    digest = sha256_file(npz_path)
    manifest = {
        "dataset": cfg["dataset"]["name"],
        "strategy": splits["strategy"],
        "holdout_isolation": splits.get("holdout_isolation", "none"),
        "seed": splits["seed"],
        "fractions": splits["fractions"],
        "held_out_classes": splits["held_out_classes"],
        "n_rows_considered": int(len(df)),
        "partition_stats": stats,
        "index_file": str(npz_path),
        "npz_sha256": digest,
        "exact_match_pdf_table4_and_6": all_exact,
    }
    write_json(manifest, mdir / f"splits_{cfg['dataset']['name']}.json")
    print(f"\nsplits NPZ SHA-256: {digest}")
    print(f"All counts exact match Stage 3 PDF: {all_exact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
