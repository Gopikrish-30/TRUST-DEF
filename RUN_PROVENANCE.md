# TRUST-DEF Run Provenance

This file records the exact machine, environment, dataset checksums, split isolation policy, and artifact provenance for all active **Stage 3** results in `outputs/`.

## 1. Active Windows Full-Scale Multi-Seed Run (`seeds [42, 13, 2024]`)

- **OS:** Windows 11 (`Windows-10-10.0.26200-SP0`, `AMD64`)
- **CPU:** `Intel64 Family 6 Model 140 Stepping 2, GenuineIntel`, 8 logical cores
- **RAM:** 7.65 GB physical RAM (`peak_wset_mb = 4093.3 MB` across all 18 full-scale training runs via chunked `float32` loading)
- **Python & Libraries:** Python `3.11.9`, `scikit-learn 1.6.1`, `lightgbm 4.7.0`, `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `psutil`
- **Config:** `configs/nf_ton_iot_v2.yaml` (`seeds.values: [42, 13, 2024]`, `seeds.primary: 42`, `unknown_attack.isolate_host_pairs: true`, `unknown_attack.overlap_policy: exclude_conflicting_known_flows`)
- **Trained Models (`data/processed/models/*_seed{42,13,2024}.joblib`, 18 total):**
  - `logreg` (`binary` & `multiclass`): `C=1.0`, `max_iter=2000`, `class_weight="balanced"`, `n_jobs=1` (`237.0s` binary mean total; `2245.4s` multiclass mean total)
  - `random_forest` (`binary` & `multiclass`): `n_estimators=100`, `max_depth=18`, `max_samples=0.1`, `class_weight="balanced_subsample"`, `n_jobs=2` (`169.7s` binary mean; `170.0s` multiclass mean)
  - `lightgbm` (`binary` & `multiclass`): `n_estimators=500`, `learning_rate=0.05`, `num_leaves=64`, `class_weight="balanced"`, `n_jobs=-1` (`246.2s` binary mean; `2026.8s` multiclass mean)
  - All 18 runs write cryptographic `.provenance.json` sidecars verified via `sha256` against `NF-ToN-IoT-v2.csv`, `splits_NF-ToN-IoT-v2.npz`, feature schema, and model hyperparameters.

## 2. Dataset Provenance & Zero-Overlap Split Audit

- **Primary (`NF-ToN-IoT-v2.csv`):** UQ RDM NetFlow v2 BagIt release (`RAiD 102.100.100/388313`, Bagging date `2023-05-11`), `16,940,496` rows, `2,676,491,000` bytes, SHA-256 `7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081` (SHA-1 `c0e014512c9a825146c52982d3cf12d3fce1ccc9`).
- **Cross-Dataset Target (`NF-UNSW-NB15-v2.csv`):** UQ RDM NetFlow v2 BagIt release, `2,390,275` rows, SHA-1 `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0`.
- **Stage 3B Zero-Overlap Protocol (Approach A, `exclude_conflicting_known_flows`):**
  - `unknown_holdout` (`dos` + `injection`): `1,397,074` flows across `256` `(IPV4_SRC_ADDR, IPV4_DST_ADDR)` pairs.
  - `excluded_overlap`: `5,543,314` known-class flows (`35.66%` of known flows / `32.72%` of dataset) on the `94` host pairs shared with `unknown_holdout`.
  - Remaining known partitions (`10,000,108` flows across `31,389` host pairs): `train` (`6,635,735`, `18,833` pairs), `calibration` (`480,567`, `4,709` pairs), `validation` (`1,669,076`, `3,139` pairs), `test` (`1,214,730`, `4,708` pairs).
  - Verified invariants in `data/manifests/splits_NF-ToN-IoT-v2.json`: `known_partitions_host_pair_isolated == true`, `unknown_overlap_with_known_pairs == 0`, `unknown_overlap_with_known_flows == 0` (`100.0%` strictly disjoint held-out flows).
  - Documented limitation: unstratified host-pair grouping after exclusion left `0` `ransomware` flows in `test` (`backdoor`: `2`, `xss`: `6`, `mitm`: `65`).

## 3. Active Stage 3 Outputs vs. Archived Baselines

All active metrics in `outputs/metrics/`, predictions in `outputs/predictions/`, models in `data/processed/models/`, figures in `outputs/figures/`, and tables in `outputs/tables/` correspond strictly to the **Stage 3 zero-overlap, 3-seed (`[42, 13, 2024]`) full-scale Windows execution**:
- Core pipeline outputs (`train_manifest`, `detection`, `calibration`, `uncertainty`, `unknown_attack`, tie-aware `risk_coverage`, `ablation`, `cross_dataset_*_to_NF-UNSW-NB15-v2_*`, consolidated `final_results_manifest.json`)
- Dataset integrity & uniform reservoir correlation audit (`data/manifests/audit_NF-ToN-IoT-v2.json`: `200,000` rows uniformly sampled across all `17/17` chunks, `seed=0`) and zero-overlap split audit (`data/manifests/splits_NF-ToN-IoT-v2.json`)
- Post-hoc multi-seed Windows audit (`outputs/metrics/posthoc_windows_audit.json` via `scripts/posthoc_windows_audit.py`: 18 runs + 500× stratified exact-AUROC cluster bootstraps + 9 UNSW transfer evaluations + Windows efficiency)
- Stage 3 drift & synthetic robustness (`outputs/metrics/drift_NF-ToN-IoT-v2.json` and `outputs/metrics/robustness_NF-ToN-IoT-v2_random_forest_binary.json` via `scripts/run_windows_drift_robustness.py`)
- Stage 3 training & execution logs in `experiments/logs/stage3_training.log` and `experiments/manifests/run_manifest.json`

**Archived / Preserved Artifacts (Never Confused with Active Stage 3 Results):**
- **`outputs/archive_stage2_overlap_seed42/` (Gitignored locally; indexed by tracked `experiments/manifests/stage2_archive_manifest.json`):** `84` files (`492.14 MB`, SHA-256 verified) preserving the Stage 2 `seed 42` baseline (with `94`-pair overlap and `3,199,345` test flows) strictly for Stage 2 vs. Stage 3 protocol comparison.
- **`outputs/archive_mac_dev_2M/`:** Early 2M Mac development artifacts archived prior to full-scale Windows execution.
- **`experiments/logs/full_pipeline_execution.log`:** Legacy manual summary log from early October runs; active Stage 3 provenance lives in `experiments/logs/stage3_training.log` and `outputs/metrics/final_results_manifest.json`.
