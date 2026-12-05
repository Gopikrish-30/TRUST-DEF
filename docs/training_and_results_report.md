# TRUST-DEF: Full-Scale Training Results, Evaluation, and Empirical Findings

**End-to-End Windows Full-Scale Evaluation Report (`seed 42`)**  
*Project:* TRUST-DEF (Leakage-Aware Trustworthiness Evaluation for NetFlow Network Intrusion Detection)  
*Primary Benchmark:* `NF-ToN-IoT-v2` (16,940,496 standardized NetFlow records, 2.68 GB)  
*Transfer Target:* `NF-UNSW-NB15-v2` (2,390,275 standardized NetFlow records, 421.4 MB)  
*Provenance:* Windows 11 (8 logical cores, 7.65 GB RAM, Python 3.11.9, `seed 42`); see [`RUN_PROVENANCE.md`](../RUN_PROVENANCE.md)

---

## 1. Executive Summary

This report summarizes the verified Windows full-scale (`seed 42`) evaluation of **TRUST-DEF** across all **16,940,496 flows** of `NF-ToN-IoT-v2` and **2,390,275 flows** of `NF-UNSW-NB15-v2` with shortcut feature removal (IPs, ports, `MIN_TTL`/`MAX_TTL` dropped), host-pair-isolated known partitions (`train`/`calibration`/`validation`/`test`), documented held-out attack host-pair overlap (`94/256` pairs), and a strictly disjoint `162`-pair sensitivity analysis.

### Key Empirical Findings (Positive and Negative)
1. **Strong In-Distribution Discrimination:** Tree ensembles achieve `>0.99` binary Macro-F1 (Random Forest: **0.9939**, LightGBM: **0.9945**) and MCC **0.9878–0.9891** on `3,199,345` test flows. Multiclass Random Forest reaches Weighted-F1 **0.9852** and MCC **0.9813** (Macro-F1 **0.6183** due to extreme minority classes).
2. **Modest Calibration Gains on Binary Trees, Failure on Balanced Multiclass LightGBM (H1):** Binary RF (`0.83% -> 0.49%` ECE) and binary LightGBM (`0.69% -> 0.50%` ECE) are already well-calibrated before scaling. Multiclass RF ECE drops from **1.57% to 0.91%**. Conversely, `class_weight="balanced"` destabilized multiclass LightGBM (`25.97%` error, `25.78%` ECE, NLL `7.12 -> 1.21` after `T=6.43`).
3. **Strong In-Distribution Error Detection (H2):** Predictive entropy ranks classification mistakes above correct flows with AUROC **0.9948** (RF binary, capturing **90.8%** of errors in the top 1% and **98.3%** in the top 5% most uncertain flows) and **0.9606** (RF multiclass; `1-MSP` captures **81.1%** in the top 5%).
4. **Asymmetric Held-Out Family Separation & Host-Pair Overlap / Stratified Exact-AUROC Audit (H3):** On `1,397,074` held-out flows (`256` pairs; `dos`: `712,609`; `injection`: `684,465`), multiclass RF ranks held-out traffic with AUROC **0.9208** (entropy; three-stratum exact-AUROC 95% CI `[0.8736, 0.9727]`) / **0.9261** (`1-MSP`, 95% CI `[0.8834, 0.9732]`). However, at the 5% validation-FPR threshold, overall recall is modest (**18.1%–28.5%**) because `dos` blends into known `mitm`/`ddos` (`10.1%` missed as `Benign`) and validation/test class-mix shift lowered realised test FPR to `0.3%–0.8%`. Furthermore, because held-out classes are removed prior to known-class group splitting, `94` of `256` held-out pairs (`1,352,794` flows, `96.83%`) overlap with known partitions (`train`: 62, `calibration`: 8, `validation`: 13, `test`: 11); as a sensitivity analysis on the **`162` disjoint pairs (`44,280` flows, `3.17%`)**, two-sample exact-AUROC resampling yields **`0.9469`** (`95% CI [0.9030, 0.9839]`, disjoint recall CI `[0.0061, 0.6698]` via `1-MSP`) for multiclass RF and **`0.9891`** (`[0.9808, 0.9963]`) for binary RF, which is treated as sensitivity evidence rather than standalone proof of pair-invariant generalization.
5. **High-Coverage Selective Deferral via MSP (`ACCEPT` vs. `DEFER`, H4):** Using tie-aware complete-block evaluation (`right_continuous_tie_block_step`), multiclass RF has a retrospective test-curve bound of **98.66%** (`AURC = 0.000571`), and deferring the top 20% most uncertain flows lowers residual error from `1.49%` to **0.0092%** (`lightgbm/multiclass`, `logreg/binary`, and `logreg/multiclass` have **0.00%** retrospective coverage under complete-tie evaluation; `lightgbm/multiclass` tie-aware AURC is **0.262425**). Resolving validation probability ties strictly under `MSP >= tau_val` as an empirical validation operating point (not a formal distribution-free risk guarantee) yields: `random_forest/multiclass` `tau_val = 0.825042` (`87.32%` val coverage @ `0.9930%` val risk -> **95.20%** test coverage @ **0.3073%** risk); `lightgbm/binary` `0.601670` (`99.38%` @ `0.9994%` -> **99.89%** @ **0.2888%**); `random_forest/binary` `0.656689` (`98.51%` @ `1.0000%` -> **99.56%** @ **0.1757%**). Meanwhile, `logreg/binary` (whose `1,556` ties at `1.0` yielded `18.64%` actual validation risk), `logreg/multiclass`, and `lightgbm/multiclass` conservatively abstain completely (`tau_val = 1.01`, `0.00%` coverage). Notably, `drift.py` is implemented standalone for covariate monitoring, whereas `weighted_trust_score` in `decision_policy.py` fixes `drift=0` and `ood=1-MSP` and does **not** beat raw `MSP` (`AURC = 0.000607` vs. `0.000571` on multiclass RF; parity on binary RF `2.697e-5`).
6. **Cross-Dataset Transfer Collapse & Uncertainty Alert:** Zero-shot transfer `NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2` collapses discrimination (`MCC ≈ 0`, RF attack recall `6.6%`), while RF's mean predictive entropy rises **14.22×** (`0.0408 -> 0.5799`, deferring **78.1%** of foreign flows) and LightGBM's rises **6.52×** (`0.0355 -> 0.2316`, deferring **27.2%** with a `6×` higher error rate on deferred flows and `0.744` UNSW error-detection AUROC). Note that full-scale inference uses single `seed 42` with 500-replicate host-pair cluster bootstrap 95% CIs (not multi-seed averages), and `evidence_log.py` is a unit-tested prototype not yet wired into the CLI runner.
7. **Windows Offline Batch-Inference CPU Throughput:** Including preprocessing (`2.33 µs`), temperature scaling, and entropy scoring on an offline 50,000-flow batch (excluding live packet capture or SOC orchestration), batch-inference latency is **2.82 µs** (`355k rec/s`) for LogReg binary, **9.42 µs** (`106k rec/s`) for RF binary, **7.00 µs** (`143k rec/s`) for RF multiclass, and **16.20 µs** (`62k rec/s`) for LightGBM binary.

---

## 2. Data Hygiene & Partitioning Scope (Known Isolation vs. Held-Out Overlap)

- **Primary (`NF-ToN-IoT-v2`):** `16,940,496` flows, 10 classes. Dropped: `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`, `MIN_TTL`, `MAX_TTL` (`37` model features retained). Streaming data audit (`data/manifests/audit_NF-ToN-IoT-v2.json`) confirmed `0` exact duplicates and bounded uniform label correlations across `200,000` rows sampled from all `17/17` chunks (`max |r| = 0.3600` for `TCP_WIN_MAX_IN`; `MIN_TTL`/`MAX_TTL` `0.2874`/`0.2864`).
- **Grouped Host-Pair Splitting:** `31,483` unique `(src_ip, dst_ip)` pairs across known classes are strictly isolated between `train` (`18,890`), `calibration` (`4,722`), `validation` (`3,149`), and `test` (`4,722`); held-out `dos`+`injection` spans `256` pairs (`94` overlapping known splits; `162` strictly disjoint).
- **Realised Partitions (from `data/manifests/splits_NF-ToN-IoT-v2.json`):**
  - `train`: `9,234,364` (`54.51%`)
  - `calibration`: `2,066,011` (`12.20%`)
  - `validation`: `1,043,702` (`6.16%`, `53.1%` Benign, `0` `backdoor`/`ransomware` due to unstratified group splitting)
  - `test`: `3,199,345` (`18.89%`, `18.4%` Benign)
  - `unknown_holdout`: `1,397,074` (`8.25%`: `dos` `712,609` + `injection` `684,465`)

---

## 3. Baseline Discrimination (`3,199,345` Test Flows)

| Model Family | Task | Macro-F1 | Weighted-F1 | Balanced Acc | MCC | AUROC (or Macro OvR) | AUPRC (or Macro OvR) | Test Error Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | Binary | **0.9939** | **0.9963** | **0.9950** | **0.9878** | **0.9999** | **1.0000** | **0.37%** (11,732) |
| **LightGBM** | Binary | **0.9945** | **0.9967** | **0.9959** | **0.9891** | **0.9998** | **1.0000** | **0.33%** (10,559) |
| **Logistic Regression** | Binary | 0.7099 | 0.7924 | 0.8052 | 0.4917 | 0.8928 | 0.9346 | 23.12% (739,846) |
| **Random Forest** | Multiclass | **0.6183** | **0.9852** | **0.6304** | **0.9813** | **0.9180** | **0.6292** | **1.49%** (47,662) |
| **LightGBM** | Multiclass | 0.4666 | 0.7346 | 0.4987 | 0.6952 | 0.7299 | 0.4134 | 25.97% (830,839) |
| **Logistic Regression** | Multiclass | 0.5284 | 0.8437 | 0.5661 | 0.7688 | 0.8318 | 0.5664 | 19.62% (627,581) |

*(Weighted-OvR multiclass AUROC/AUPRC: RF `0.9996 / 0.9983`, LightGBM `0.8457 / 0.6529`, LogReg `0.9613 / 0.9063`.)*

---

## 4. Calibration, Error Detection, Held-Out Families & Selective Deferral

### 4.1 Temperature Scaling Calibration (`2,066,011` Calibration → `3,199,345` Test Flows)
Fitted via bounded scalar optimization (`scipy.optimize.minimize_scalar`) on `log(p)` pseudo-logits:

| Model Family | Task | $T^*$ | Standard ECE | Adaptive ECE | NLL | Brier Score |
|---|---|---:|---|---|---|---|
| **Random Forest** | Binary | 0.8127 | 0.83% → **0.49%** | 0.78% → **0.34%** | 0.0155 → 0.0115 | 0.0058 → 0.0052 |
| **Random Forest** | Multiclass | 0.8631 | 1.57% → **0.91%** | 1.44% → **0.76%** | 0.0518 → 0.0467 | 0.0242 → 0.0229 |
| **LightGBM** | Binary | 0.9034 | 0.69% → **0.50%** | 0.66% → **0.45%** | 0.0157 → 0.0140 | 0.0059 → 0.0056 |
| **LightGBM** | Multiclass | 6.4271 | 25.78% → 17.81% | 25.76% → 20.26% | 7.1191 → 1.2077 | 0.5181 → 0.4787 |
| **Logistic Regression** | Binary | 1.1272 | 17.94% → 18.63% | 20.05% → 21.23% | 0.4822 → 0.4863 | 0.2682 → 0.2775 |
| **Logistic Regression** | Multiclass | 1.3494 | 13.39% → 16.89% | 14.85% → 16.68% | 0.7117 → 0.7060 | 0.2854 → 0.3133 |

### 4.2 Error Detection & Empirical Top-k% Capture
*(Note: for binary tasks, predictive entropy, `1-MSP`, and `1-margin` are monotone transforms of each other and yield identical rankings.)*

| Model Family | Task | Entropy AUROC [95% Group CI] | Entropy AUPRC | Top 1% Errors Caught | Top 5% Errors Caught | Top 20% Errors Caught |
|---|---|---|---:|---:|---:|---:|
| **Random Forest** | Binary | **0.9948** `[0.9841, 0.9975]` | 0.4228 | **90.80%** | **98.34%** | **99.86%** |
| **LightGBM** | Binary | **0.9768** `[0.9590, 0.9931]` | 0.2805 | 76.43% | 84.85% | 99.66% |
| **Random Forest** | Multiclass (Entropy / `1-MSP`) | **0.9606** `[0.9351, 0.9841]` / **0.9707** | 0.2447 / 0.3463 | 18.48% / 26.21% | 72.49% / **81.09%** | 99.25% / **99.50%** |
| **LightGBM** | Multiclass | 0.4921 `[0.4813, 0.5042]` | 0.2603 | 0.85% | 1.28% | 2.63% |
| **Logistic Regression** | Binary | 0.8786 `[0.7371, 0.9303]` | 0.8114 | 3.72% | 21.02% | 69.47% |

### 4.3 Held-Out Attack Families (`dos` = 712,609; `injection` = 684,465)

| Model Family | Task | Overall Entropy AUROC [Stratified Exact 95% CI] | `dos` Miss as Benign / Val-5% Recall | `injection` Miss as Benign / Val-5% Recall |
|---|---|---|---:|---:|
| **Random Forest** | Multiclass | **0.9208** `[0.8736, 0.9727]` (`1-MSP`: 0.9261 `[0.8834, 0.9732]`) | 10.10% / 4.43% (`1-MSP`: 13.16%) | 3.01% / 32.36% (`1-MSP`: **44.51%**) |
| **Random Forest** | Binary | **0.8194** `[0.7166, 0.9044]` | 10.00% / 16.70% | 2.13% / 10.49% |
| **LightGBM** | Binary | **0.7903** `[0.6093, 0.9093]` | 10.05% / 11.37% | 2.78% / 12.91% |
| **LightGBM** | Multiclass | 0.5159 `[0.4971, 0.5465]` | 7.76% / 0.00% | 16.97% / 10.70% |

*Host-pair disjointness & three-stratum exact-AUROC check:* Three-stratum host-pair resampling (`11` shared pairs weighted identically, `4,711` known-only, `245` unknown-only; exact unquantized tie-aware AUROC) yields 95% entropy AUROC CIs of `[0.8736, 0.9727]` (multiclass RF), `[0.7166, 0.9044]` (binary RF), and `[0.6093, 0.9093]` (binary LightGBM). As a sensitivity analysis on the `162` strictly disjoint pairs (`44,280` flows, `3.17%`), two-sample exact-AUROC bootstrap gives **0.9469** `[0.9030, 0.9839]` (multiclass RF), **0.9891** `[0.9808, 0.9963]` (binary RF), and **0.8522** `[0.7390, 0.9389]` (binary LightGBM), while disjoint threshold-based recall CIs span `[0.0061, 0.6698]` (multiclass RF `1-MSP`) and provide only sensitivity evidence given the `3.17%` subset size.

---

## 5. Cross-Dataset Transfer (`NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2`, `2,390,275` Flows)

| Model | Macro-F1 / MCC | ToN Test Entropy → UNSW Entropy (Surge) | UNSW Error-Det AUROC | UNSW ECE (Uncal → Cal) | Deferral @ Val 5% FPR (Accepted vs. Deferred Err) |
|---|---|---|---|---|---|
| **Random Forest** | 0.4960 / -0.0035 | 0.0408 → **0.5799** (**14.22×**) | **0.7340** | 24.18% → 20.52% | **78.09%** (`6.58%` vs. `11.61%`) |
| **LightGBM** | 0.4715 / -0.0543 | 0.0355 → **0.2316** (**6.52×**) | **0.7440** | 6.66% → 7.52% | **27.24%** (`4.68%` vs. `28.39%`) |
| **Logistic Regression** | 0.2898 / -0.0747 | 0.5078 → 0.3357 (`0.66×`) | 0.3214 | 53.29% → 51.37% | 3.91% (`64.25%` vs. `36.35%`) |

---

## 6. Windows Offline Batch-Inference CPU Efficiency (`50,000`-Flow Batch, `n_repeat=5`, Excludes Live Capture)

Preprocessing alone takes `2.33 µs/rec` (`428.5k rec/s`).

| Model Family | Task | `predict_proba` Only | End-to-End (Prep + Cal + Entropy) | End-to-End Throughput | Loaded RSS Delta |
|---|---|---:|---:|---:|---:|
| **Logistic Regression** | Binary | 0.38 µs | **2.82 µs** | 354.8k rec/s | 0.00 MB |
| **Logistic Regression** | Multiclass | 0.60 µs | **4.01 µs** | 249.7k rec/s | 0.01 MB |
| **Random Forest** | Binary | 6.70 µs | **9.42 µs** | 106.2k rec/s | 53.05 MB |
| **Random Forest** | Multiclass | 3.95 µs | **7.00 µs** | 142.9k rec/s | 128.91 MB |
| **LightGBM** | Binary | 13.60 µs | **16.20 µs** | 61.7k rec/s | 2.92 MB |
| **LightGBM** | Multiclass | 171.37 µs | **176.11 µs** | 5.7k rec/s | 16.32 MB |
