# Experiment Protocol and Metrics

Each experiment names the module that produces it, the partitions it reads, and the
metrics reported. All metrics are computed from stored predictions in
`outputs/predictions/` — never recomputed ad hoc, never hand-entered.

Partitions: **train** (fit), **calibration** (calibration + thresholds),
**validation** (threshold/normaliser selection), **test** (final reporting),
**unknown_holdout** (held-out `dos` + `injection`, used only for unknown-attack).

---

## Experiment A — Standard classification  (`train_baselines.py`, `evaluation.py`)
- Train LogReg / RandomForest / LightGBM, binary + multiclass (`seed 42` on full run + 500x host-pair cluster bootstrap 95% CIs).
- Tune on train/validation only.
- **Metrics:** macro-F1, weighted-F1, balanced accuracy, MCC, per-class
  precision/recall/F1, confusion matrix, AUROC, AUPRC. Report mean ± std over seeds.

## Experiment B — Calibration  (`calibration.py`)
- Fit temperature scaling on the **calibration** partition; evaluate on **test**.
- **Metrics:** ECE (15 bins), Brier score, NLL, accuracy; reliability-diagram bins
  before vs after. Hypothesis H1: calibrated ECE ≤ uncalibrated ECE.

## Experiment C — Error detection by uncertainty  (`uncertainty.py`)
- On **test**, define error indicator `pred ≠ true`.
- Score with entropy, −MSP, −margin.
- **Metrics:** AUROC / AUPRC for ranking errors above correct predictions.

## Experiment D — Distribution shift  (`drift.py`)
- Reference = **train**; compare to **validation**, **test**, **unknown_holdout**.
- **Metrics:** per-feature PSI and JS; mean/max PSI; counts of features with
  PSI>0.1 (moderate) and >0.25 (significant). Output labelled covariate-shift only.

## Experiment E — Unknown attack classes  (`unknown_attack.py`)
- `dos`, `injection` held out of all known partitions (enforced + unit-tested).
- OOD score = entropy or 1−MSP; threshold chosen on **validation** known scores at
  a target FPR (default 5%).
- **Metrics:** known-vs-unknown AUROC / AUPRC; unknown recall at threshold; benign
  false-positive rate. Reports detection as *unknown/suspicious*, not family naming.

## Experiment F — Controlled perturbation (`robustness.py`)
- Per-feature bounds; clean vs perturbed **test** copies.
- **Metrics:** detection degradation, trust-score change, validity caveats.

## Experiment G — Selective prediction (`decision_policy.py`)
- Compare raw-confidence thresholding vs trust score; thresholds/normalisers from
  **validation**; curves on **test**.
- **Metrics:** risk–coverage curve, AURC (lower better), risk at fixed coverage
  (0.8), coverage at fixed risk (0.01; reporting both the test-curve bound and
  the untouched validation-calibrated operating point), fraction deferred
  (2-way `ACCEPT`/`DEFER` gate). Hypothesis **H4**.
- Reports `trust_improves_over_baseline` boolean (the decision gate).

## Experiment H — Cross-dataset generalisation (`cross_dataset.py`)
- Train on NF-ToN-IoT-v2; test on NF-UNSW-NB15-v2 (identical 43-feature schema;
  NF-CSE-CIC-IDS2018-v2 not evaluated). Report transfer honestly, including failures.

## Experiment I — Ablation & efficiency (`ablation.py`, `efficiency.py`, `posthoc_windows_audit.py`)
- Variants: baseline; +calibration; +uncertainty; +drift/OOD; +trust policy; and
  leave-one-component-out.
- **Metrics:** macro-F1/MCC, calibration, unknown-attack AUROC, risk at coverage,
  plus offline batch-inference latency, throughput, loaded RSS memory, and model
  size (50k-flow batch; excludes live packet capture or SOC integration; supporting
  operational benchmarks alongside `H1–H4`).

---

## Statistical reporting
- Full-scale Windows (`16.94M`) evaluation uses `seed 42` paired with
  500-replicate `(src_ip, dst_ip)` host-pair cluster bootstrap 95% confidence
  intervals (earlier small-scale development sweeps used multiple seeds and are
  archived separately; full-scale results must not be reported as multi-seed
  averages).
- Bootstrap confidence intervals for key metrics where appropriate.
- Predefine the primary comparison to avoid cherry-picking.
- Report negative results and cases where trust signals fail.
- Never compare across different splits or feature pipelines as if directly comparable.
