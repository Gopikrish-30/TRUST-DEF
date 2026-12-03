# TRUST-DEF Run Provenance

This file records the exact machine, environment, dataset checksums, and artifact provenance for the active results in `outputs/`.

## 1. Active Windows Full-Scale Run (`seed 42`)

- **OS:** Windows 11 (`Windows-10-10.0.26200-SP0`, `AMD64`)
- **CPU:** `Intel64 Family 6 Model 140 Stepping 2, GenuineIntel`, 8 logical cores
- **RAM:** 7.65 GB physical RAM
- **Python & Libraries:** Python `3.11.9`, `scikit-learn 1.6.1`, `lightgbm 4.7.0`, `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `psutil`
- **Config:** `configs/nf_ton_iot_v2.yaml` (identical to `experiments/configs/nf_ton_iot_v2_full.yaml`)
- **Models (`data/processed/models/*_seed42.joblib`):**
  - `logreg`: `C=1.0`, `max_iter=2000`, `class_weight="balanced"`
  - `random_forest`: `n_estimators=100`, `max_depth=18`, `max_samples=0.1`, `class_weight="balanced_subsample"`
  - `lightgbm`: `n_estimators=500`, `learning_rate=0.05`, `num_leaves=64`, `class_weight="balanced"`

## 2. Dataset Provenance

- **Primary (`NF-ToN-IoT-v2.csv`):** UQ RDM NetFlow v2 BagIt release (`RAiD 102.100.100/388313`, Bagging date `2023-05-11`), `16,940,496` rows, `2,676,491,000` bytes, SHA-1 `c0e014512c9a825146c52982d3cf12d3fce1ccc9`.
- **Cross-Dataset Target (`NF-UNSW-NB15-v2.csv`):** UQ RDM NetFlow v2 BagIt release, `2,390,275` rows, SHA-1 `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0`.
- **Host-Pair Grouping:** `31,645` unique `(IPV4_SRC_ADDR, IPV4_DST_ADDR)` pairs total (`31,483` in known classes; `4,722` in test; `256` in held-out `dos`+`injection`).

## 3. Active Outputs vs. Archived Mac Dev Files

All active metrics in `outputs/metrics/`, predictions in `outputs/predictions/`, models in `data/processed/models/`, figures in `outputs/figures/`, and tables in `outputs/tables/` correspond strictly to the **Windows full-scale `seed 42` run**:
- Core pipeline outputs (`train_manifest`, `detection`, `calibration`, `uncertainty`, `unknown_attack`, tie-aware `risk_coverage`, `ablation`, `cross_dataset_*_to_NF-UNSW-NB15-v2_*`, consolidated `final_results_manifest.json`)
- Dataset integrity & uniform reservoir correlation audit (`data/manifests/audit_NF-ToN-IoT-v2.json`: Windows 11, Python `3.11.9`, `200,000` rows uniformly sampled across all `17/17` chunks, `seed=0`) and split host-pair overlap audit (`data/manifests/splits_NF-ToN-IoT-v2.json`)
- Post-hoc Windows audit (`outputs/metrics/posthoc_windows_audit.json` via `scripts/posthoc_windows_audit.py`)
- Windows full-scale drift & robustness (`outputs/metrics/drift_NF-ToN-IoT-v2.json` and `outputs/metrics/robustness_NF-ToN-IoT-v2_random_forest_binary.json` via `scripts/run_windows_drift_robustness.py`)
- Windows offline batch-inference efficiency (`outputs/metrics/efficiency_NF-ToN-IoT-v2.json` extracted from `posthoc_windows_audit.json`)

**Archived / Superseded Artifacts:**
- Mac 2M dev artifacts (`seed13` and `seed2024` models/predictions with RF `300` unconstrained trees, plus old Mac `efficiency`, `ToN->ToN` 2M baseline) are archived in `outputs/archive_mac_dev_2M/` and excluded from all active tables/figures.
- `experiments/logs/full_pipeline_execution.log` is a manually compiled summary log from the initial Oct 25–26 run (and contained stale references to `90x`, `0.0064`, and `0.040 us`); active ground truth is in `outputs/metrics/*.json`.
