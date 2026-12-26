# TRUST-DEF: Final Research Integrity, Statistical Validation & Stage 3 Finalization Audit

- **Repository:** `Gopikrish-30/TRUST-DEF`
- **Review Branch:** `audit/joint-bootstrap-tie-check` (Stage 1–2 checkpoint: `877082d`; Stage 3 work builds cleanly on top)
- **Base / Untouched Branch:** `master` / `origin/master` (`c0e7284`, unmodified throughout Stage 1, Stage 2, and Stage 3)
- **Primary Evaluation Dataset:** `NF-ToN-IoT-v2` (`16,940,496` flows, `2,676,491,000` bytes, SHA-256 `7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081`)
- **Cross-Dataset Transfer Target:** `NF-UNSW-NB15-v2` (`2,390,275` flows, SHA-1 `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0`)

---

## 1. Stage 1–2 Audit History (Closed & Preserved)

All Stage 1–2 technical corrections (`F1`–`F7` — tie-aware risk-coverage, uniform 200k reservoir key alignment across all `17/17` chunks, split host-pair audit & three-stratum exact-AUROC bootstrap, artifact cryptographic provenance, `65` tests, and `877082d` validation) remain intact and are documented in git history (`1614da9..877082d`).

Two items that were marked deferred at Stage 2 (`F3`: held-out `94`-pair overlap requiring re-splitting + full retraining, and `F8`: single `seed 42` compute constraint + final venue selection) are resolved in **Stage 3** below.

---

## 2. Stage 3 Execution Summary (`3A`–`3E`)

### Stage 3A — Stage 2 Baseline Archival (`e6ca11f`)
- Archived all `84` Stage 2 active files (`492,144,030` bytes) into gitignored `outputs/archive_stage2_overlap_seed42/`, verified **`84/84` SHA-256 checksums (`PASSED_ALL_SHA256_MATCH`)**, and committed the tracked index [`experiments/manifests/stage2_archive_manifest.json`](../experiments/manifests/stage2_archive_manifest.json).

### Stage 3B — Strictly Overlap-Free Splits (`9e6cee9`)
- Implemented **Approach A (`exclude_conflicting_known_flows`)** in [`src/trust_def/splitting.py`](../src/trust_def/splitting.py) and [`configs/nf_ton_iot_v2.yaml`](../configs/nf_ton_iot_v2.yaml).
- **Verified Partition & Conservation Accounting (`data/manifests/splits_NF-ToN-IoT-v2.json`):**
  - `unknown_holdout` (`dos`: `712,609`; `injection`: `684,465`): `1,397,074` flows (`256` pairs).
  - `excluded_overlap`: `5,543,314` known-class flows (`35.66%` of known flows across `94` conflicting host pairs).
  - Isolated known splits (`10,000,108` flows across `31,389` pairs): `train` `6,635,735` (`18,833` pairs), `calibration` `480,567` (`4,709`), `validation` `1,669,076` (`3,139`), `test` `1,214,730` (`4,708`).
  - Verified invariants: `known_partitions_host_pair_isolated == true`, `unknown_overlap_with_known_pairs == 0`, `unknown_overlap_with_known_flows == 0`, row sum `== 16,940,496`.
  - Documented limitation: unstratified host-pair grouping after excluding conflicting pairs left **`0` `ransomware`**, `2` `backdoor`, `6` `xss`, and `65` `mitm` flows in `test`.
- Added 5 new zero-overlap splitting/conservation tests in [`tests/test_splitting.py`](../tests/test_splitting.py) (raising the automated test suite from `65` to **`70` passing tests**).

### Stage 3C — Multi-Seed (`[42, 13, 2024]`) Full-Scale Execution & Compute Profile
- Switched dataset bundle loading ([`src/trust_def/datasets.py`](../src/trust_def/datasets.py), `1fdd916` + `7b1a3d3`) to chunked `float32` streaming with overflow-safe clipping (`[float32.min, float32.max]`) and instrumented per-run wall time and `psutil` RSS (`peak_wset_mb`).
- Executed **all `18` full-scale runs** sequentially (`3` seeds × `6` model/task configs, `0` errors) cleanly within **`4,093.3 MB` peak working-set RAM** on the `7.65 GB` Windows host (`experiments/logs/stage3_training.log`).
- Re-ran all downstream evaluation phases (`evaluate`, `calibrate`, `uncertainty`, `unknown`, `riskcoverage`, `ablation`, `drift`, `robustness`, `crossdataset`, `efficiency`), updated [`scripts/posthoc_windows_audit.py`](../scripts/posthoc_windows_audit.py) for multi-seed + 500× stratified exact-AUROC bootstrap + zero-overlap safety, and regenerated all figures (`fig0`–`fig6`), LaTeX tables (`table1`–`table3`, `table5`–`table7`), `final_results_manifest.json`, and `run_manifest.json`.

### Stage 3D — Stage 2 vs. Stage 3 Key Scientific Shifts

| Model / Task | Stage 2 MCC / F1 (`seed 42`) | Stage 3 MCC (3-Seed Mean ± Std) | Stage 2 Full Holdout OOD AUROC | Stage 3 Zero-Overlap OOD AUROC | Stage 2 -> Stage 3 Selective Cov. | Key Takeaway |
|---|---:|---:|---:|---:|---|---|
| `random_forest/binary` | `0.9878 / 0.9939` | **`0.9849 ± 0.0003`** | `0.8178` (`0.9891` disj.) | **`0.9349 ± 0.0076`** | `99.56%` -> **`97.27%`** (`0.1315%` risk) | OOD ranking jumped `+0.117` once conflicting pairs left training |
| `lightgbm/binary` | `0.9891 / 0.9945` | **`0.9854 ± 0.0001`** | `0.7807` (`0.8522` disj.) | **`0.9265 ± 0.0011`** | `99.89%` -> **`98.04%`** (`0.2472%` risk) | Cleanly stable across all 3 seeds; `+0.146` OOD gain |
| `random_forest/multiclass` | `0.9813 / 0.6183` | **`0.9823 ± 0.0001`** | `0.9248` (`0.9469` disj.) | **`0.9611 ± 0.0058`** | `95.20%` -> **`95.55%`** (`0.1091%` risk) | Macro-F1 `0.5672` reflects `0` test `ransomware`; OOD `+0.036` |
| `lightgbm/multiclass` | `0.6952 / 0.4666` | `0.4784 ± 0.3611` | `0.5176` | `0.6458 ± 0.2062` | `0%` -> `89.37%` (`s42`) / **`0%` (`s13,s2024`)** | **Multi-seed audit caught catastrophic `seed 13/2024` divergence** |
| `logreg/binary` | `0.4917 / 0.7099` | `0.7779 ± 0.0000` | `0.3556` | `0.2224 ± 0.0000` | `0.00%` -> `0.00%` (`tau=1.01`) | Conservative full abstention |
| `logreg/multiclass` | `0.7688 / 0.5284` | `0.7629 ± 0.0000` | `0.5124` | `0.6154 ± 0.0000` | `0.00%` -> `0.00%` (`tau=1.01`) | Conservative full abstention |

- **Cross-Dataset Transfer Finding (`NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2`):** RF mean entropy still surges **`12.73×`** (`0.0410 -> 0.5222`, `MCC = 0.0161`), yet validation-to-test covariate shift (`validation mean_PSI = 0.3065` vs `test mean_PSI = 0.0864`) pushed RF's binary 5% validation quantile to `0.6534` nats (near `ln(2)=0.6931`), lowering validation-threshold UNSW deferral from `78.09%` (Stage 2) to `4.05% ± 0.63%`.

### Stage 3E — Venue Decision Note (Action Required by Author)
- **Current Template:** [`paper/manuscript/main.tex`](../paper/manuscript/main.tex) uses `\documentclass[journal,10pt,twocolumn]{IEEEtran}` cleanly; we did **not** independently switch publishers/templates.
- **Recommended Target Venues (Awaiting Explicit Author Approval):**
  1. **IEEE Transactions on Information Forensics and Security (TIFS)** / **IEEE Transactions on Network and Service Management (TNSM)** / **IEEE Access** — compatible directly with existing `IEEEtran` LaTeX formatting.
  2. **USENIX Security / RAID** — requires switching from `IEEEtran` to the respective conference LaTeX style once approved.
  3. **Excluded:** Elsevier *Computers & Security* (2024 moratorium on standard ML-based IDS papers).

---

## 3. Remaining Limitations & Honest Stage 3 Readiness Verdict

- **Resolved in Stage 3:** Held-out host-pair overlap (`0/256` pairs overlapping), multi-seed evaluation (`18/18` runs across `[42, 13, 2024]`), consolidated Stage 3 figures/tables/manifests, and full documentation sync.
- **Remaining Disclosed Limitations:**
  1. Unstratified Approach A pair exclusion leaves `0` `ransomware` (and single-digit `backdoor`/`xss`) flows in `test`.
  2. Multiclass LightGBM with `class_weight="balanced"` diverges on seeds `13` and `2024` (disclosed openly as a negative multi-seed stability result).
  3. Cross-dataset binary entropy quantile (`0.6534` nats) saturates near `ln(2)` under validation PSI drift (`0.3065`), weakening thresholded UNSW deferral despite a `12.73×` entropy surge.
  4. `weighted_trust_score` keeps `drift=0`, `evidence_log.py` remains an unintegrated unit-tested prototype, static scalar calibration does not provide distribution-free conformal guarantees, and **target publication venue/template awaits author sign-off** (`IEEEtran` kept in place).
- **Review-Branch Readiness:** `audit/joint-bootstrap-tie-check` is ready for independent inspection and author venue decision before merging into `master` (`master` remains untouched at `c0e7284`).
