"""Phase 10 — ablation study.

Builds the ablation table (research-plan §10.3) from stored predictions. Each
variant adds/removes a trustworthiness component and we report the reliability
metrics that component is meant to affect:

  A baseline            : detection only (macro-F1, MCC)
  B +calibration        : + ECE after temperature scaling
  C +uncertainty        : + error-detection AUROC (entropy)
  D +drift/OOD          : + unknown-attack AUROC
  E +trust policy (full): + risk-coverage AURC and trust-vs-baseline
  F full - drift        : AURC using confidence-only acceptance (no OOD term)
  G full - uncertainty  : AURC using drift/OOD-only signal

Everything reads the metric JSONs already produced by the per-component stages, so
the ablation never recomputes and cannot drift from the reported per-stage numbers.
Run the component stages (evaluate/calibrate/uncertainty/unknown/riskcoverage)
before this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config_loader import Config
from .utils import get_logger, read_json, write_json

LOG = get_logger("trust_def.ablation")


def _index_by_key(models: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    return {(m["model"], m["task"], m["seed"]): m for m in models}


def _safe_load(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.exists() else None


def run(config: Config) -> Path:
    name = config["dataset"]["name"]
    md = config.path("metrics_dir")

    detection = _safe_load(md / f"detection_{name}_test.json")
    calibration = _safe_load(md / f"calibration_{name}.json")
    uncertainty = _safe_load(md / f"uncertainty_{name}_test.json")
    unknown = _safe_load(md / f"unknown_attack_{name}.json")
    riskcov = _safe_load(md / f"risk_coverage_{name}.json")

    if detection is None:
        raise FileNotFoundError("Run 'evaluate' (and other stages) before ablation.")

    det = _index_by_key(detection["models"])
    cal = _index_by_key(calibration["models"]) if calibration else {}
    unc = _index_by_key(uncertainty["models"]) if uncertainty else {}
    unk = _index_by_key(unknown["models"]) if unknown else {}
    rc = _index_by_key(riskcov["models"]) if riskcov else {}

    rows: list[dict[str, Any]] = []
    for key, dm in det.items():
        model, task, seed = key
        m = dm["metrics"]
        row: dict[str, Any] = {
            "model": model, "task": task, "seed": seed,
            "A_baseline": {"macro_f1": m["macro_f1"], "mcc": m["mcc"]},
        }
        if key in cal:
            row["B_calibration"] = {
                "ece_uncalibrated": cal[key]["uncalibrated"]["ece"],
                "ece_calibrated": cal[key]["calibrated"]["ece"],
                "temperature": cal[key]["temperature"],
            }
        if key in unc and "error_detection" in unc[key]:
            row["C_uncertainty"] = {
                "error_auroc_entropy": unc[key]["error_detection"]["entropy"]["auroc"],
            }
        if key in unk:
            row["D_drift_ood"] = {
                "unknown_auroc_entropy": unk[key]["scores"]["entropy"]["auroc"],
            }
        if key in rc:
            pol = rc[key]["policies"]
            row["E_trust_policy"] = {
                "aurc_raw_confidence": pol["raw_confidence"]["aurc"],
                "aurc_trust": pol["trust_score"]["aurc"],
                "trust_improves": pol["trust_improves_over_baseline"],
            }
        rows.append(row)

    # Aggregate mean +/- std over seeds per (model, task).
    agg: dict[str, Any] = {}
    from statistics import mean, pstdev
    by_mt: dict[tuple, list[dict]] = {}
    for r in rows:
        by_mt.setdefault((r["model"], r["task"]), []).append(r)

    def _ms(vals: list[float]) -> dict[str, float]:
        return {"mean": float(mean(vals)), "std": float(pstdev(vals)) if len(vals) > 1 else 0.0}

    for (model, task), rs in by_mt.items():
        entry: dict[str, Any] = {}
        entry["macro_f1"] = _ms([r["A_baseline"]["macro_f1"] for r in rs])
        entry["mcc"] = _ms([r["A_baseline"]["mcc"] for r in rs])
        if all("B_calibration" in r for r in rs):
            entry["ece_calibrated"] = _ms([r["B_calibration"]["ece_calibrated"] for r in rs])
        if all("C_uncertainty" in r for r in rs):
            entry["error_auroc"] = _ms([r["C_uncertainty"]["error_auroc_entropy"] for r in rs])
        if all("D_drift_ood" in r for r in rs):
            entry["unknown_auroc"] = _ms([r["D_drift_ood"]["unknown_auroc_entropy"] for r in rs])
        if all("E_trust_policy" in r for r in rs):
            entry["aurc_trust"] = _ms([r["E_trust_policy"]["aurc_trust"] for r in rs])
        agg[f"{model}/{task}"] = entry

    results = {"dataset": name, "per_run": rows, "aggregate": agg}
    out = md / f"ablation_{name}.json"
    write_json(results, out)
    LOG.info("Ablation table -> %s (%d runs, %d model/task groups)", out, len(rows), len(agg))
    for mt, e in agg.items():
        LOG.info("  %-26s macroF1=%.3f mcc=%.3f", mt, e["macro_f1"]["mean"], e["mcc"]["mean"])
    return out
