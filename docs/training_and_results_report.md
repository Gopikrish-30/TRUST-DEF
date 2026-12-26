# TRUST-DEF: Stage 3 Full-Scale Multi-Seed Results & Comparative Analysis

**End-to-End Windows Full-Scale Evaluation Report (`seeds [42, 13, 2024]`, Zero Host-Pair Overlap)**  
*Project:* TRUST-DEF (Leakage-Aware Trustworthiness Evaluation for NetFlow Network Intrusion Detection)  
*Primary Benchmark:* `NF-ToN-IoT-v2` (16,940,496 standardized NetFlow records, 2.68 GB)  
*Transfer Target:* `NF-UNSW-NB15-v2` (2,390,275 standardized NetFlow records, 421.4 MB)  
*Provenance:* Windows 11 (8 logical cores, 7.65 GB RAM, Python 3.11.9, seeds `42, 13, 2024`); see [`RUN_PROVENANCE.md`](../RUN_PROVENANCE.md)

---

## 1. Executive Summary

This report documents the completed **Stage 3** evaluation of **TRUST-DEF** under **strict Approach A zero-overlap host-pair isolation** (`exclude_conflicting_known_flows`) and **three-seed replication (`[42, 13, 2024]`, 18 total full-scale runs)** paired with 500-replicate host-pair cluster bootstrap 95% confidence intervals. Stage 2's overlap-contaminated baseline (`seed 42`, `94` shared pairs) is archived with verified SHA-256 checksums in `outputs/archive_stage2_overlap_seed42/` (indexed in [`experiments/manifests/stage2_archive_manifest.json`](../experiments/manifests/stage2_archive_manifest.json)).

### Key Empirical Findings (Positive, Negative, and Stage 2 vs. Stage 3 Shifts)
1. **Strict Zero-Overlap Splitting (Stage 3B):** Excluding the `5,543,314` known-class flows (`35.66%` of known flows across `94` host pairs shared with `dos`+`injection`) produces `10,000,108` strictly isolated known flows across `31,389` unique `(src_ip, dst_ip)` pairs and `1,397,074` held-out flows across `256` pairs with **verified `0` known/unknown overlap (`100.0%` disjoint)**. Due to unstratified group assignment on scarce minority pairs (`mitm`: `1,669`, `ransomware`: `3,425` remaining), `test` (`1,214,730` flows) has `0` `ransomware`, `2` `backdoor`, `6` `xss`, and `65` `mitm` flows.
2. **Consistent Binary & Multiclass RF Performance Across Seeds (Stage 3C):** Binary RF (`Macro-F1 = 0.9924 ± 0.0001`, `MCC = 0.9849 ± 0.0003`) and Binary LightGBM (`Macro-F1 = 0.9927 ± 0.0001`, `MCC = 0.9854 ± 0.0001`) replicate tightly across all 3 seeds. Multiclass RF achieves `0.9823 ± 0.0001` MCC and `0.9914` Weighted-F1 (`0.5672 ± 0.0336` Macro-F1 due to scarce/absent test minority classes).
3. **Critical Negative Discovery — Seed-Dependent LightGBM Multiclass Collapse:** Under `class_weight="balanced"` across 4,600:1 class imbalance, LightGBM multiclass succeeded on `seed 42` (`MCC = 0.9852`, error `0.78%`, OOD AUROC `0.9375`) but catastrophically diverged on `seed 13` (`MCC = 0.1703`, error `49.13%`) and `seed 2024` (`MCC = 0.2796`, error `50.36%`, `OOD AUROC = 0.5000`), giving mean `MCC = 0.4784 ± 0.3611`.
4. **Calibration (H1):** Random Forest (`0.70% -> 0.50%` binary, `1.07% -> 0.31%` multiclass) and binary LightGBM (`0.40% -> 0.45%`) are naturally well-calibrated. Linear Logistic Regression stays heavily miscalibrated (`29.73% -> 37.36%` binary; `26.23% -> 39.54%` multiclass).
5. **In-Distribution Error Detection (H2):** RF achieves **`0.9801 ± 0.0002`** binary entropy AUROC (`41.91%` errors caught in top 1%, `87.30%` in top 5% on `seed 42`) and **`0.9707 ± 0.0015`** multiclass entropy AUROC (**`0.9762 ± 0.0019`** via `1-MSP`, capturing `90.64%` in top 5% on `seed 42`).
6. **Zero-Overlap Removal Strengthens Held-Out OOD Ranking (H3):** Removing overlapping pairs from training improved full-holdout entropy AUROC relative to Stage 2: Multiclass RF rose **`0.9208 -> 0.9611 ± 0.0058`** (`seed 42`: `0.9558`, 95% CI `[0.9284, 0.9752]`, `46.49%` 5% val-FPR recall vs. `48.47%` `injection` / `46.43%` `dos` on `seed 42`); Binary RF jumped **`0.8178 -> 0.9349 ± 0.0076`**; Binary LightGBM rose **`0.7807 -> 0.9265 ± 0.0011`**.
7. **Tie-Safe Selective Deferral (`ACCEPT` vs. `DEFER`, H4):** Validation-calibrated cutoffs (`MSP >= tau_val` at `<=1%` empirical validation risk) automate **`97.27%`** (`0.1315%` risk, RF binary), **`98.04%`** (`0.2472%` risk, LightGBM binary), and **`95.55%`** (`0.1091%` risk, RF multiclass) across all 3 seeds, while Logistic Regression and collapsed LightGBM seeds enforce complete deferral (`0.00%` coverage). `weighted_trust_score` (`drift=0`) remains inferior or tied vs. raw `MSP`.
8. **Cross-Dataset Transfer Threshold Fragility (`NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2`, 3 Seeds):** Classification collapses (`MCC = 0.0161 ± 0.0105` RF; `0.0058 ± 0.0196` LightGBM). While RF mean entropy still surges **`12.73×`** (`0.0410 -> 0.5222`), validation-to-test covariate shift (`validation mean_PSI = 0.3065` vs `test mean_PSI = 0.0864`) inflated RF's binary 5% validation quantile to `0.6534` nats (near `ln(2)=0.6931`), lowering validation-threshold UNSW deferral from `78.09%` (Stage 2) to **`4.05% ± 0.63%`**.

---

## 2. Partition Composition & Approach A Exclusion Impact (Stage 3B)

| Partition | Stage 2 Baseline (`94` pairs overlap) | Stage 3 Zero-Overlap (Approach A) | Unique Host Pairs (Stage 3) | Notes |
|---|---:|---:|---:|---|
| `train` | `9,234,364` (`54.51%`) | **`6,635,735`** (`39.17%`) | `18,833` | Feature scaler + models fitted here only |
| `calibration` | `2,066,011` (`12.20%`) | **`480,567`** (`2.84%`) | `4,709` | Scalar $T^*$ optimization |
| `validation` | `1,043,702` (`6.16%`) | **`1,669,076`** (`9.85%`) | `3,139` | `mean_PSI=0.3065` vs train |
| `test` | `3,199,345` (`18.89%`) | **`1,214,730`** (`7.17%`) | `4,708` | `0` `ransomware`, `2` `backdoor`, `6` `xss` |
| `unknown_holdout` | `1,397,074` (`8.25%`) | **`1,397,074`** (`8.25%`) | `256` | `dos`: `712,609`; `injection`: `684,465`; `0` overlap |
| `excluded_overlap` | `0` (`94` overlapping pairs) | **`5,543,314`** (`32.72%`) | `94` | `35.66%` of known flows excluded (`Benign` `17.2%`, `ddos` `86.7%`, `xss` `60.3%`, `mitm` `78.4%`) |
| **Total `NF-ToN-IoT-v2`** | `16,940,496` | **`16,940,496`** | `31,645` | Exact row conservation verified |

---

## 3. Stage 2 Baseline vs. Stage 3 Multi-Seed (`[42, 13, 2024]`) Comparison (Stage 3D)

| Model / Task | Stage 2 MCC / F1 (`seed 42`) | Stage 3 MCC (3-Seed Mean ± Std) | Stage 3 Macro-F1 (Mean ± Std) | Stage 2 Unknown Ent. AUROC | Stage 3 Zero-Overlap Unknown Ent. AUROC | Stage 2 Val-Cal Test Cov. | Stage 3 Val-Cal Test Cov. (Risk) |
|---|---|---|---|---:|---:|---:|---:|
| `random_forest/binary` | `0.9878 / 0.9939` | **`0.9849 ± 0.0003`** | **`0.9924 ± 0.0001`** | `0.8178` (`0.9891` disj.) | **`0.9349 ± 0.0076`** | `99.56%` (`0.1757%`) | **`97.27%`** (`0.1315%`) |
| `lightgbm/binary` | `0.9891 / 0.9945` | **`0.9854 ± 0.0001`** | **`0.9927 ± 0.0001`** | `0.7807` (`0.8522` disj.) | **`0.9265 ± 0.0011`** | `99.89%` (`0.2888%`) | **`98.04%`** (`0.2472%`) |
| `logreg/binary` | `0.4917 / 0.7099` | `0.7779 ± 0.0000` | `0.8849 ± 0.0000` | `0.3556` | `0.2224 ± 0.0000` | `0.00%` | `0.00%` (`tau=1.01`) |
| `random_forest/multiclass` | `0.9813 / 0.6183` | **`0.9823 ± 0.0001`** | `0.5672 ± 0.0336` | `0.9248` (`0.9469` disj.) | **`0.9611 ± 0.0058`** | `95.20%` (`0.3073%`) | **`95.55%`** (`0.1091%`) |
| `lightgbm/multiclass` | `0.6952 / 0.4666` | `0.4784 ± 0.3611` *(seed 42: `0.9852`)* | `0.3299 ± 0.1711` | `0.5176` | `0.6458 ± 0.2062` *(seed 42: `0.9375`)* | `0.00%` | `29.79%` *(seed 42: `89.37%`; 13/2024: `0%`)* |
| `logreg/multiclass` | `0.7688 / 0.5284` | `0.7629 ± 0.0000` | `0.3542 ± 0.0000` | `0.5124` | `0.6154 ± 0.0000` | `0.00%` | `0.00%` (`tau=1.01`) |

---

## 4. Training Resource Footprint, Drift, Synthetic Robustness, Cross-Dataset & Batch Efficiency

- **Training Compute & Memory (`18` runs on Windows 11, 7.65 GB RAM, `peak_wset_mb = 4093.3 MB` flat):**
  - `logreg/binary`: `237.0s` mean total (`218.6s` fit); `random_forest/binary`: `169.7s` (`138.0s` fit); `lightgbm/binary`: `246.2s` (`165.3s` fit)
  - `random_forest/multiclass`: `170.0s` (`138.8s` fit); `lightgbm/multiclass`: `2026.8s` (`920.3s` fit); `logreg/multiclass`: `2245.4s` (`2233.8s` fit)
- **Feature Covariate Drift (`drift_NF-ToN-IoT-v2.json` vs `train`):**
  - `validation`: `mean_PSI = 0.3065`, `max_PSI = 0.6590` (`23/37 > 0.25`)
  - `test`: `mean_PSI = 0.0864`, `max_PSI = 0.3773` (`4/37 > 0.25`)
  - `unknown_holdout`: `mean_PSI = 1.4937`, `max_PSI = 6.9169` (`23/37 > 0.25`)
- **Synthetic Robustness (`robustness_NF-ToN-IoT-v2_random_forest_binary.json`, `seed 42`):** Clean accuracy `0.9927`, entropy `0.0424`, weighted trust `0.9684`; drops to `0.6271` under Gaussian noise (`mag=2.0`, trust `-0.5634`), `0.6648` under scaling (`5.0×`, trust `-0.4448`), `0.6987` under missingness (`trust -0.2796`), `0.6697` under zeroing (`trust -0.3180`).
- **Cross-Dataset Transfer (`NF-UNSW-NB15-v2`, 2.39M flows, 3 seeds):** `random_forest/binary` `MCC = 0.0161 ± 0.0105`, entropy surge **`12.73×`** (`0.0410 -> 0.5222`), `ErrAUC = 0.5449 ± 0.0309`, UNSW deferral `4.05% ± 0.63%`; `lightgbm/binary` `MCC = 0.0058 ± 0.0196`, entropy surge **`4.90×`** (`0.0311 -> 0.1525`), `ErrAUC = 0.3850 ± 0.1220`, UNSW deferral `0.62% ± 0.85%`.
- **Windows Offline 50k-Batch CPU Latency (`seed 42`, excludes live NIC capture):** Preprocessing `1.52 µs/rec` (`659.0k rec/s`); end-to-end (`prep + cal + entropy + MSP`): LogReg Binary `1.76 µs` (`568.4k rec/s`), RF Binary `5.13 µs` (`194.8k rec/s`), RF Multiclass `7.83 µs` (`127.8k rec/s`), LightGBM Binary `11.62 µs` (`86.0k rec/s`), LightGBM Multiclass `191.85 µs` (`5.2k rec/s`).
