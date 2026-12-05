# TRUST-DEF: Final Research Integrity, Statistical Validation & Reproducibility Audit

- **Repository:** `Gopikrish-30/TRUST-DEF`
- **Review Branch:** `audit/joint-bootstrap-tie-check` (starting commit: `696ddfa`)
- **Base / Untouched Branch:** `master` / `origin/master` (`c0e7284`, unmodified throughout audit)
- **Primary Evaluation Dataset:** `NF-ToN-IoT-v2` (`16,940,496` flows, SHA-1 `c0e014512c9a825146c52982d3cf12d3fce1ccc9`)
- **Cross-Dataset Transfer Target:** `NF-UNSW-NB15-v2` (`2,390,275` flows, SHA-1 `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0`)
- **Audit Scope:** Full inspection of source modules (`src/trust_def/`), scripts (`scripts/`), configs (`configs/`), active metric JSONs (`outputs/metrics/`), dataset/split manifests (`data/manifests/`), tests (`tests/`), figures/tables (`outputs/figures/`, `outputs/tables/`), and manuscript/documentation (`README.md`, `RUN_PROVENANCE.md`, `docs/`, `paper/manuscript/`).

---

## 1. Executive Audit Summary & Finding Classifications

| ID | Area | Severity | Finding Summary | Root Cause | Verification Status |
|---|---|---|---|---|---|
| **F1** | [`src/trust_def/decision_policy.py`](../src/trust_def/decision_policy.py) | High | Partial-tie risk–coverage curve & optimistic AURC/coverage (`lightgbm/multiclass` `2.55%` -> `0.00%`; `random_forest/binary` spurious `trust_improves=True` artifact) | `risk_coverage_curve()` used raw `np.argsort(-score)` without complete tie-block grouping, and `evaluate_policies()` lacked validation-threshold calibration under `score >= tau` | **FIXED AND VERIFIED** |
| **F2** | [`src/trust_def/data_audit.py`](../src/trust_def/data_audit.py) | High | Label correlation audit originally sampled only `2,000` rows from Chunk 0 (`0–999,999`); subsequent `argpartition` reservoir patch also misaligned `res_keys` vs. `(res_X, res_y, res_chunk_ids)` on Chunk 2+ | Initial cap bug (`len(sample_rows) * chunk_size < sample_cap * 4`), followed by interleaved `combined_keys[keep_idx]` vs. grouped `[old_keep, new_keep]` order; fixed via `np.concatenate([res_keys[old_keep], chunk_keys[new_keep]])` + exact multi-chunk priority test | **FIXED AND VERIFIED** |
| **F3** | [`src/trust_def/splitting.py`](../src/trust_def/splitting.py) | High | Unknown-attack holdout (`dos` + `injection`) shares `94` of `256` host pairs (`1,352,794` flows, `96.83%`) with known partitions (`train`/`cal`/`val`/`test`) | `make_splits()` extracted `held_out_classes` before assigning `(src_ip, dst_ip)` groups across known rows; added `audit_host_pair_overlap()` detection & `162`-pair disjoint sensitivity analysis, while saved full-run splits still retain the `94`-pair overlap | **FIXED BUT NOT FULLY REPRODUCED** (audit & disjoint sensitivity fixed and verified; overlap-free re-splitting & full retraining deferred to Stage 3 compute) |
| **F4** | [`scripts/posthoc_windows_audit.py`](../scripts/posthoc_windows_audit.py) | High | Independent unknown-attack bootstrap ignored `11` shared `test`/unknown pairs, used `HIST_BINS=1000` histogram AUROC, and rank-selected validation cutoff could violate `<=1%` risk under `MSP >= tau` | Independent multinomial sampling over unaligned indices; quantized `_histogram_auc` mislabeled as exact; validation ties (`1,556` on `logreg/binary`, `177` on `rf/multiclass`, `9` on `lgb/binary`) | **FIXED AND VERIFIED** |
| **F5** | [`src/trust_def/train_baselines.py`](../src/trust_def/train_baselines.py) | High | Artifact reuse checked only file existence and `len(preds) == len(test)` without config/dataset/split/schema hashes | `train_one()` and `run()` lacked cryptographic provenance verification and safe stale-artifact archiving; provenance-gating implemented & tested, while existing `seed 42` models were provenance-backfilled post-hoc via `get_params()` check | **FIXED AND VERIFIED (GATING & TESTS) / NOT RETRAINED END-TO-END** |
| **F6** | `README.md`, `RUN_PROVENANCE.md`, `scripts/generate_architecture_diagram.py`, `docs/`, `paper/manuscript/` | Medium | Architecture diagrams mixed standalone PSI/JS drift and retrospective test-curve numbers into the validation-calibrated gate; outdated macOS audit note, `39` test count, absolute leakage claims, and old AURC numbers (`0.000570`/`0.169969`) | Diagram/docs drafted prior to tie-aware recalculation and empirical validation-calibrated threshold audit | **FIXED AND VERIFIED** |
| **F7** | [`paper/manuscript/MANUSCRIPT.md`](../paper/manuscript/MANUSCRIPT.md) vs. [`main.tex`](../paper/manuscript/main.tex) | Medium | `MANUSCRIPT.md` cited Elsevier *Computers & Security* (which instituted a 2024 ML-heavy submission moratorium) while `main.tex` uses `IEEEtran` | Target venue selection remained undecided after initial drafting | **FIXED AND VERIFIED** (target venue flagged as pending decision; aligned to `IEEEtran` format without fabricating Elsevier compliance) |
| **F8** | [`src/trust_def/evidence_log.py`](../src/trust_def/evidence_log.py), [`src/trust_def/splitting.py`](../src/trust_def/splitting.py) | Low / Scope | `evidence_log.py` is not invoked by `trust_def.run`; full-scale run uses single `seed 42` + 500× cluster bootstrap rather than multi-seed training | Architectural scope & 7.65 GB single-machine compute budget | **UNRESOLVED / DOCUMENTED LIMITATION** (explicitly scoped in manuscript, docs, and protocol; requires compute + CLI wiring if full integration is desired later) |

---

## 2. Detailed Statistical & Methodological Corrections

### 2.1 Tie-Aware Risk–Coverage Evaluation & Recalculated Results (F1)
- **Root Cause:** `np.argsort(-acceptance_score)` in [`risk_coverage_curve`](../src/trust_def/decision_policy.py) broke ties arbitrarily, generating intermediate coverage points inside identical-score plateaus. Consequently, cumulative risk and integrated AURC depended on input row ordering, and `coverage_at_risk()` could accept a subset of tied observations yielding an unattainable operating point under `score >= tau`.
- **Correction:**
  - Refactored `risk_coverage_curve()` to aggregate observations by unique descending `acceptance_score` using complete tie-block boundaries (`block_ends = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])`).
  - Defined AURC via exact right-continuous step integration on `(0, 1]` (`aurc_convention = "right_continuous_tie_block_step"`): `sum_b (cov_b - cov_{b-1}) * selective_risk_b`. This guarantees constant all-tied inputs yield `aurc == full_coverage_risk` rather than `0.0`.
  - Added strict validation (`ValueError` on `NaN`, `Inf`, mismatched lengths, or `correct` outside `[0, 1]`), safe empty-array handling, [`calibrate_acceptance_threshold()`](../src/trust_def/decision_policy.py), and [`evaluate_threshold_policy()`](../src/trust_def/decision_policy.py) with conservative full-abstention fallback (`feasible=False`, `coverage=0.0`).
- **Observed Impact on Recalculated [`outputs/metrics/risk_coverage_NF-ToN-IoT-v2.json`](../outputs/metrics/risk_coverage_NF-ToN-IoT-v2.json) (`3,199,345` test flows; `seed 42`):**

| Model / Task | Unique MSP Scores | Old AURC -> Recalculated Tie-Aware AURC | Old Coverage@1% -> Tie-Aware Coverage@1% (Test Curve) | Trust AURC (Tie-Aware) | Validation-Calibrated Test Coverage (Test Risk) |
|---|---:|---|---|---:|---|
| `random_forest/binary` | `90,529` | `0.00002679` -> `0.00002697` | `100.0%` -> `100.0%` | `0.00002697` (`improved=False`) | **`99.56%`** (`0.1757%` risk, `tau=0.656689`) |
| `lightgbm/binary` | `68,861` | `0.00008874` -> `0.00008868` | `100.0%` -> `100.0%` | `0.00008868` (`improved=False`) | **`99.89%`** (`0.2888%` risk, `tau=0.601670`) |
| `random_forest/multiclass` | `186,559` | `0.00056989` -> **`0.00057097`** | `98.6610%` -> **`98.6605%`** | **`0.00060669`** (`improved=False`) | **`95.20%`** (`0.3073%` risk, `tau=0.825042`) |
| `logreg/binary` | `659,315` | `0.092663` -> **`0.098538`** | `0.0002%` -> **`0.00%`** | `0.098446` (`improved=True`) | `0.00%` (full deferral, `tau=1.01`, `1,556` val ties -> `18.64%` actual val risk) |
| `logreg/multiclass` | `598,476` | `0.083007` -> `0.081429` | `0.00003%` -> **`0.00%`** | `0.082200` (`improved=False`) | `0.00%` (full deferral, `tau=1.01`) |
| `lightgbm/multiclass` | `5,406` | `0.169969` -> **`0.262425`** | `2.5508%` -> **`0.00%`** | **`0.262758`** (`improved=False`) | `0.00%` (full deferral, `tau=1.01`) |

*Key insight:* Tie-aware evaluation eliminated the spurious `trust_improves=True` artifact on `random_forest/binary` and exposed that `lightgbm/multiclass`'s previously reported `2.55%` coverage at `1%` risk was an artifact of splitting `17.8%`-ECE overconfident top-confidence ties.

### 2.2 Uniform Reservoir Dataset Audit (F2)
- **Root Cause:** [`audit()`](../src/trust_def/data_audit.py) evaluated `len(sample_rows) * chunk_size < sample_cap * 4`, stopping permanently after Chunk 0 (`0–999,999`) with `2,000` rows instead of `200,000` rows across the `16.94M`-row file.
- **Correction & Rerun Evidence:** Replaced with streaming uniform priority-reservoir sampling (`sampling_method: "uniform_priority_reservoir"`, `sample_seed=0`, `sample_cap=200,000`) and reran `python -m trust_def.run audit --config configs/nf_ton_iot_v2.yaml` on all `16,940,496` flows of `NF-ToN-IoT-v2.csv`:
  - Observed rows: `16,940,496` (`matches_expected: true`, exact duplicate rows: `0`).
  - Correlation sample size: **`200,000`** across **`17/17`** chunks (previously `2,000` from `1` chunk on macOS).
  - Top label correlations shifted materially once all 17 chunks were represented uniformly with aligned priority keys (`TCP_WIN_MAX_IN = 0.3600`; `L4_DST_PORT` changed from `0.55` to `-0.1078`; `MIN_TTL`/`MAX_TTL` changed from `0.01` in Chunk 0 to `0.2874`/`0.2864` globally; no numeric feature exceeded `|r| > 0.9`).

### 2.3 Host-Pair Isolation vs. Held-Out Overlap & Stratified Exact-AUROC Bootstrap (F3, F4)
- **Manifest Verification ([`data/manifests/splits_NF-ToN-IoT-v2.json`](../data/manifests/splits_NF-ToN-IoT-v2.json) + [`outputs/metrics/posthoc_windows_audit.json`](../outputs/metrics/posthoc_windows_audit.json)):**
  - **Known partitions (`31,483` unique host pairs):** strictly isolated (`train`: `18,890`, `calibration`: `4,722`, `validation`: `3,149`, `test`: `4,722`; pairwise overlap `== 0`).
  - **Held-out attack isolation (`256` host pairs, `1,397,074` flows):** `94` pairs (`1,352,794` flows, `96.83%`) also occur in known splits (`train`: `62`, `calibration`: `8`, `validation`: `13`, `test`: `11`), while **`162` pairs (`44,280` flows, `3.17%`)** are strictly disjoint.
- **Three-Stratum Exact-AUROC Bootstrap (`N_BOOT=500`, `seed=42`):**
  - `_stratified_group_bootstrap_unknown()` resamples the `11` shared pairs once (applying identical weights to known & unknown flows), `4,711` known-only pairs independently, and `245` unknown-only pairs independently, computing unquantized tie-aware AUROC via `_exact_weighted_aurocs_from_weights()` (`< 1e-12` vs. `sklearn.metrics.roc_auc_score`):
    - `random_forest/multiclass`: entropy AUROC `0.9208`, stratified 95% CI `[0.8736, 0.9727]`; `1-MSP` `0.9261` `[0.8834, 0.9732]`.
    - Strictly disjoint `162`-pair sensitivity check: `0.9469` `[0.9030, 0.9839]` for multiclass RF (threshold recall CI `[0.0061, 0.6698]`), `0.9891` `[0.9808, 0.9963]` for binary RF (`[0.3575, 0.9958]`). Interpreted strictly as sensitivity evidence due to the `3.17%` subset size.

### 2.4 Artifact Provenance Verification & Invalidation (F5)
- [`src/trust_def/train_baselines.py`](../src/trust_def/train_baselines.py) now writes `.provenance.json` sidecars (`git_commit`, `config_hash`, `dataset_identifier` size+SHA-256, `split_manifest_hash`, `feature_schema_hash`, `seed`, `hyperparameters`, `library_versions`, `python_version`, `timestamp_utc`, `evaluation_protocol`, `artifact_paths`) for both the preprocessor and every trained `(model, task, seed)` run, refuses unsafe reuse on missing/mismatched metadata, and archives stale artifacts before retraining.
- All six existing `seed 42` `.joblib` models on disk were verified against [`configs/nf_ton_iot_v2.yaml`](../configs/nf_ton_iot_v2.yaml) (`get_params()` match) and [`splits_NF-ToN-IoT-v2.npz`](../data/manifests/splits_NF-ToN-IoT-v2.npz), and provenance metadata was written to [`outputs/metrics/train_manifest_NF-ToN-IoT-v2.json`](../outputs/metrics/train_manifest_NF-ToN-IoT-v2.json) and [`outputs/metrics/final_results_manifest.json`](../outputs/metrics/final_results_manifest.json).

---

## 3. Reproducibility & Verification Evidence

- **Expanded Test Suite:** `pytest -ra` -> **`65` passed (`100%`)**:
  - `39` original tests (splitting, preprocessing, calibration, metrics, robustness, cross-dataset, ablation, efficiency, evidence log)
  - `4` audit helper tests ([`tests/test_posthoc_audit_helpers.py`](../tests/test_posthoc_audit_helpers.py)): tie-block threshold rejection, `1.01` fallback, exact weighted AUROC vs. `sklearn`, three-stratum shared-pair weight coupling
  - `15` comprehensive policy tests ([`tests/test_decision_policy_comprehensive.py`](../tests/test_decision_policy_comprehensive.py)): identical scores, tied blocks across boundaries, perfect/all-wrong predictions, empty/single arrays, zero acceptance, `NaN`/`Inf`/mismatched inputs, validation vs. retrospective scoping
  - `7` integration/leakage/provenance tests ([`tests/test_pipeline_integrity.py`](../tests/test_pipeline_integrity.py)): multi-chunk uniform reservoir coverage (`4/4` chunks), multi-chunk exact full-stream priority alignment regression (`5/5` chunks), small/empty CSV handling, deterministic sampling, injected feature-label leakage detection (`|r| > 0.9`), injected host-pair split leakage detection, and provenance invalidation across modified config, split manifest, dataset, and missing sidecar
- **Static & Config Verification:** `compileall` across `src/` & `scripts/`, YAML loading of both configs (`configs/nf_ton_iot_v2.yaml`, `configs/nf_unsw_nb15_v2.yaml`), and all `trust_def` module imports passed (`STATIC_CHECKS=PASSED`).
- **Artifacts Regenerated After Final Code Fixes:**
  - `python -m trust_def.run riskcoverage --config configs/nf_ton_iot_v2.yaml`
  - `python -m trust_def.run ablation --config configs/nf_ton_iot_v2.yaml`
  - `python -m trust_def.run audit --config configs/nf_ton_iot_v2.yaml`
  - `python scripts/generate_architecture_diagram.py` & `python scripts/generate_publication_artifacts.py`
  - Machine-readable consolidated manifest [`outputs/metrics/final_results_manifest.json`](../outputs/metrics/final_results_manifest.json)

---

## 4. Commits on `audit/joint-bootstrap-tie-check` (Ahead of `master` @ `c0e7284`)

- Prior branch commits up to starting point `696ddfa`:
  - `abd3d2f`: Joint union bootstrap & tie-safe 1% validation risk checks
  - `513ec95` & `9427a43`: Validation-calibrated operating points & empirical-vs-guarantee wording
  - `392d91d` & `f1c8f2c`: Three-stratum exact-AUROC bootstrap & sensitivity framing
  - `f77fe2c` & `696ddfa`: Results table CIs, README test count & known-split scope alignment
- Comprehensive audit commits created cleanly on top of `696ddfa`:
  - `1614da9`: `fix: tie-aware risk-coverage, uniform reservoir sampling, split overlap audit, and artifact provenance`
  - `17d6dc9`: `results: regenerate tie-aware risk-coverage, 200k reservoir audit, provenance manifest, and figures`
  - `956caad`: `docs,tests: add 21 verification tests, sync manuscript, and publish FINAL_RESEARCH_AUDIT.md`
  - *(Current Stage 1–2 completion commit on top of `956caad`)*: `fix: align reservoir sampling keys, add multi-chunk regression test, and rerun audit`

---

## 5. Remaining Limitations & Merge-Readiness Assessment

- **Remaining Scientific/Engineering Limitations:**
  1. Single random seed (`seed 42`) for full `16.94M` training; uncertainty relies on 500× host-pair cluster bootstrap CIs.
  2. Held-out attack overlap (`94/256` pairs, `96.83%` flows) remains an inherent limitation of separating `dos`/`injection` before host-pair grouping; re-splitting held-out pairs exclusively requires full retraining across `9.23M` rows (~multi-hour compute).
  3. Static scalar temperature calibration (`T*`), empirical validation risk bounds (not distribution-free conformal guarantees), standalone `drift.py` (`drift=0` in `weighted_trust_score`), unintegrated `evidence_log.py` prototype, offline batch timing (not live NIC capture), and pending final journal/template decision (*Computers & Security* ML moratorium vs. `IEEEtran`).
- **Merge Readiness:** **TECHNICAL AUDIT COMPLETE (`master` held at `c0e7284` pending Stage 3 research finalization if required before submission).** All verified bugs in risk–coverage tie handling, multi-chunk reservoir key alignment, artifact provenance, three-stratum exact-AUROC bootstrap, and documentation/manuscript alignment are fixed, regenerated from real stored predictions/CSV data, and backed by `65` passing automated tests.
