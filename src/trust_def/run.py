"""TRUST-DEF command-line entry point.

Usage:
    python -m trust_def.run <step> --config configs/nf_ton_iot_v2.yaml

Steps:
    audit        Phase 2 dataset audit (provenance, schema, quality, leakage)
    split        Phase 3 leakage-aware train/cal/val/test + unknown holdout
    preprocess   Phase 3 fit preprocessing on train (standalone; also done in train)
    train        Phase 4 baselines (binary+multiclass, multi-seed) + save preds
    evaluate     Phase 4 detection metrics from stored predictions
    calibrate    Phase 5 temperature scaling, ECE/Brier/NLL
    uncertainty  Phase 5 entropy/MSP error ranking
    drift        Phase 6 PSI/JS covariate-shift indicators
    unknown      Phase 6 known-vs-unknown OOD evaluation
    riskcoverage Phase 7 trust score + selective policy risk-coverage
    robustness   Phase 8 controlled perturbation sensitivity
    crossdataset Phase 9 transfer to another NF-v2 dataset (needs --target-config)
    ablation     Phase 10 component ablation table (reads stored metrics)
    efficiency   Phase 10 latency/throughput/memory/overhead
    calext       Neurocomputing v2 extended calibration (temp/isotonic/beta/dirichlet)
    conformal    Neurocomputing v2 tie-aware gating, LAC/Mondrian/APS CP & CRC
    trainneural  Neurocomputing v2 FT-Transformer + Evidential + Deep Ensemble
    flowtext     Neurocomputing v2 Contrastive Flow-Text CLIP + prototype control
    all          Run the core sequence (audit..riskcoverage) then robustness,
                 ablation, efficiency (crossdataset skipped unless --target-config)
"""
from __future__ import annotations

import argparse
import sys

from .config_loader import Config
from .utils import get_logger, set_global_seed

LOG = get_logger("trust_def.run")

CORE_STEPS = [
    "audit", "split", "preprocess", "train", "evaluate",
    "calibrate", "uncertainty", "drift", "unknown", "riskcoverage",
]
EXTRA_STEPS = ["robustness", "crossdataset", "ablation", "efficiency"]
V2_STEPS = ["calext", "conformal", "trainneural", "flowtext"]
STEPS = CORE_STEPS + EXTRA_STEPS + V2_STEPS


def _dispatch(step: str, config: Config, args: argparse.Namespace) -> None:
    if step == "audit":
        from . import data_audit; data_audit.run(config)
    elif step == "split":
        from . import splitting; splitting.run(config)
    elif step == "preprocess":
        from . import datasets, preprocessing
        bundle = datasets.load_bundle(config)
        pipe, _ = preprocessing.fit_transform_train(config, bundle["train"].X)
        preprocessing.save_pipeline(config, pipe)
    elif step == "train":
        from . import train_baselines; train_baselines.run(config)
    elif step == "evaluate":
        from . import evaluation; evaluation.run(config, partition="test")
    elif step == "calibrate":
        from . import calibration; calibration.run(config)
    elif step == "uncertainty":
        from . import uncertainty; uncertainty.run(config, partition="test")
    elif step == "drift":
        from . import drift; drift.run(config)
    elif step == "unknown":
        from . import unknown_attack; unknown_attack.run(config)
    elif step == "riskcoverage":
        from . import decision_policy; decision_policy.run(config)
    elif step == "robustness":
        from . import robustness
        robustness.run(config, model=args.model, task=args.task)
    elif step == "crossdataset":
        if not args.target_config:
            LOG.warning("crossdataset skipped: provide --target-config <path>")
            return
        from . import cross_dataset
        cross_dataset.run(config, args.target_config, model=args.model, task=args.task)
    elif step == "ablation":
        from . import ablation; ablation.run(config)
    elif step == "efficiency":
        from . import efficiency; efficiency.run(config)
    elif step == "calext":
        from . import calibration_ext; calibration_ext.run(config)
    elif step == "conformal":
        from . import conformal; conformal.run(config)
    elif step == "trainneural":
        from . import train_neural; train_neural.run(config)
    elif step == "flowtext":
        from . import flow_text_clip; flow_text_clip.run(config)
    else:
        raise ValueError(f"Unknown step: {step}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trust_def.run", description="TRUST-DEF pipeline")
    parser.add_argument("step", choices=STEPS + ["all"])
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--target-config", help="Target dataset config (crossdataset)")
    parser.add_argument("--model", default="random_forest",
                        help="Model for robustness/crossdataset (default random_forest)")
    parser.add_argument("--task", default="binary", choices=["binary", "multiclass"],
                        help="Task for robustness/crossdataset (default binary)")
    args = parser.parse_args(argv)

    config = Config.load(args.config)
    set_global_seed(config.primary_seed)
    LOG.info("Loaded config %s (seed=%d)", args.config, config.primary_seed)

    if args.step == "all":
        steps = CORE_STEPS + ["robustness", "ablation", "efficiency"]
        if args.target_config:
            steps.insert(steps.index("ablation"), "crossdataset")
    else:
        steps = [args.step]

    for step in steps:
        LOG.info("=== step: %s ===", step)
        _dispatch(step, config, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
