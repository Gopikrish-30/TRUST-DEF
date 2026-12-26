"""Turnkey runner for TRUST-DEF Neurocomputing v2 upgrades.

Executes zero-retraining post-hoc upgrades on frozen Stage 3 prediction archives
first (`calext`, `conformal`), then optionally trains Option 2 neural models
(`trainneural`: FT-Transformer + Evidential + Deep Ensemble; `flowtext`:
Contrastive Flow-Text Dual Encoder + learned-prototype control).

Usage:
    # Step 1 (CPU, zero retraining, reads frozen Stage 3 .npz):
    python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode posthoc

    # Step 2 (GPU/MPS recommended, trains ONLY new Option 2 neural models):
    python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode neural
    python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode all
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trust_def import calibration_ext, conformal, flow_text_clip, train_neural
from trust_def.config_loader import Config
from trust_def.utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.run_v2")


def main() -> int:
    parser = argparse.ArgumentParser(description="TRUST-DEF Neurocomputing v2 Suite")
    parser.add_argument("--config", default="configs/neurocomputing_v2.yaml")
    parser.add_argument("--mode", choices=["posthoc", "neural", "all"], default="posthoc")
    parser.add_argument("--skip-flowtext", action="store_true")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    set_global_seed(cfg.primary_seed)
    artifacts: dict[str, str] = {}

    ds_name = cfg["dataset"]["name"]
    train_manifest = cfg.path("metrics_dir") / f"train_manifest_{ds_name}.json"

    if args.mode in ("posthoc", "all"):
        if not train_manifest.exists():
            raise FileNotFoundError(
                f"Frozen Stage 3 manifest not found: {train_manifest}. "
                "Recover/push Stage 3 artifacts first (no classical retraining needed)."
            )
        artifacts["calibration_ext"] = str(calibration_ext.run(cfg))
        artifacts["conformal_and_gating"] = str(conformal.run(cfg))

    if args.mode in ("neural", "all"):
        split_npz = cfg.path("manifests_dir") / f"splits_{ds_name}.npz"
        if not split_npz.exists():
            raise FileNotFoundError(
                f"Frozen Stage 3 split not found: {split_npz}. "
                "Copy splits_NF-ToN-IoT-v2.npz (Approach A, 0/256 overlap) before training Option 2."
            )
        artifacts["neural_manifest"] = str(train_neural.run(cfg))
        if not args.skip_flowtext:
            artifacts["flow_text_clip"] = str(flow_text_clip.run(cfg))

    out_path = cfg.path("metrics_dir") / f"neurocomputing_v2_manifest_{ds_name}.json"
    write_json({"dataset": ds_name, "mode": args.mode, "artifacts": artifacts}, out_path)
    LOG.info("Suite complete -> %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
