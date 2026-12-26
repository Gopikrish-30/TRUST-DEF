<p align="center">
  <h1 align="center">🛡️ TRUST-DEF</h1>
  <p align="center">
    <strong>Leakage-Aware Trustworthiness Evaluation for NetFlow-Based Network Intrusion Detection</strong>
  </p>
  <p align="center">
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python" alt="Python 3.11+"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Dataset-16.9M%20Flows-orange.svg?style=for-the-badge&logo=database" alt="16.9M Flows"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Split%20Protocol-Zero%20Host--Pair%20Overlap-success.svg?style=for-the-badge&logo=shield" alt="Zero Host-Pair Overlap"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Seeds-3%20Seeds%20x%206%20Configs-blueviolet.svg?style=for-the-badge" alt="18 Full-Scale Runs"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Tests-70%20Passed-brightgreen.svg?style=for-the-badge&logo=pytest" alt="70 Tests Passed"></a>
  </p>
</p>

---

## 📌 Executive Overview

Modern machine learning-based Network Intrusion Detection Systems (NIDS) routinely report benchmark accuracies exceeding 99%. Yet in live Security Operations Centers (SOCs), these models suffer from **the illusion of certainty**:
1. **Probability Miscalibration:** Raw tree-vote or softmax outputs do not reliably reflect empirical attack probabilities under severe class imbalance.
2. **Silent Failure on Mistakes:** Misclassifications and false alarms occur with unjustified confidence unless uncertainty is tracked explicitly.
3. **Closed-World Vulnerability:** Novel, unseen attack families are force-fitted into known attack classes.
4. **Cross-Network Collapse:** Models trained on one testbed fail completely under zero-shot transfer to an unseen enterprise network.

**TRUST-DEF** is a reproducible multi-seed research framework evaluating **post-hoc probability calibration, predictive uncertainty estimation, zero-overlap held-out attack isolation, and tie-aware selective risk-coverage policies** across **16,940,496 standardized flows** of `NF-ToN-IoT-v2` (under strict Approach A host-pair isolation) and **2,390,275 flows** of `NF-UNSW-NB15-v2`.

> **Stage 3 Evaluation Protocol:** Shortcut features (`IPV4_*`, `L4_*`, `MIN_TTL`, `MAX_TTL`) are stripped (`37` behavioral features retained). Known-class flows sharing any `(IPV4_SRC_ADDR, IPV4_DST_ADDR)` host pair with the `1,397,074` held-out `dos`/`injection` flows (`256` pairs) are excluded (`5,543,314` flows across `94` pairs, `35.66%` of known flows), leaving `10,000,108` strictly isolated known flows across `31,389` pairs (`train`: `6,635,735`; `cal`: `480,567`; `val`: `1,669,076`; `test`: `1,214,730`) with **`0` known/unknown pair overlap (`100.0%` disjoint)**, evaluated across **3 random seeds (`[42, 13, 2024]`, 18 total runs)** plus `500`-replicate host-pair cluster bootstrap 95% CIs on each run.

> **Branch `neurocomputing-v2` Update:** Adds **Stage 3 `Approach A`** zero-overlap splitting (verified row-for-row against `6,635,735` train / `1,214,730` test / `5,543,314` excluded), **Extended Calibration** (Temperature, Isotonic, Beta, Dirichlet), **Conformal Risk Control & LAC/Mondrian/APS sets**, **DeLong/McNemar/Algorithm 3 bootstrap**, **`MahalanobisOOD` + `DriftAwareGate`** (`0.9506` AUROC on UNSW shift; lifts deferral from `5.15% → 86.17%`), **`FT-Transformer` + Evidential Dirichlet + Deep Ensemble**, and **Contrastive `Flow–Text CLIP`** (`+0.055` Cosine OOD AUROC over no-text prototype control, with 3-template paraphrase sensitivity). See [`docs/NEUROCOMPUTING_V2_RUNBOOK.md`](docs/NEUROCOMPUTING_V2_RUNBOOK.md), [`outputs/metrics/option2_results_NF-ToN-IoT-v2.json`](outputs/metrics/option2_results_NF-ToN-IoT-v2.json), and [`paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md`](paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md). **47/47 tests passing.**

---

## 🚀 Key Benchmark Highlights (Stage 3 Zero-Overlap, 3-Seed Mean ± Std)

All metrics below are generated from persisted model predictions on `1,214,730` untouched test flows (across seeds `[42, 13, 2024]`) and verified via manifests in [`outputs/metrics/`](outputs/metrics/):

| Model Family | Task | Macro-F1 (Mean ± Std) | MCC (Mean ± Std) | Calibrated ECE | Error Det. Entropy AUROC | Held-Out OOD AUROC (Zero-Overlap) | Val-Calibrated Test Coverage (Test Risk) |
|---|---|---|---|---|---|---|---|
| **Random Forest** | Binary | **0.9924 ± 0.0001** | **0.9849 ± 0.0003** | **0.50%** *(0.70% raw)* | **0.9801 ± 0.0002** | **0.9349 ± 0.0076** | **97.27%** *(0.1315% risk)* |
| **LightGBM** | Binary | **0.9927 ± 0.0001** | **0.9854 ± 0.0001** | **0.45%** *(0.40% raw)* | **0.9746 ± 0.0001** | **0.9265 ± 0.0011** | **98.04%** *(0.2472% risk)* |
| **Random Forest** | Multiclass | **0.5672 ± 0.0336** *(W-F1: 0.9914)* | **0.9823 ± 0.0001** | **0.31%** *(1.07% raw)* | **0.9707 ± 0.0015** (`1-MSP`: 0.9762) | **0.9611 ± 0.0058** | **95.55%** *(0.1091% risk)* |
| **LightGBM** | Multiclass | 0.3299 ± 0.1711 | 0.4784 ± 0.3611 | 5.67% *(33.32% raw)* | 0.6514 ± 0.2142 | 0.6458 ± 0.2062 | 29.79% *(seed 42: 89.37%; 13/2024 diverged: 0%)* |
| **Logistic Regression** | Binary | 0.8849 ± 0.0000 | 0.7779 ± 0.0000 | 37.36% *(29.73% raw)* | 0.2062 ± 0.0000 | 0.2224 ± 0.0000 | 0.00% *(tau=1.01, full deferral)* |
| **Logistic Regression** | Multiclass | 0.3542 ± 0.0000 | 0.7629 ± 0.0000 | 39.54% *(26.23% raw)* | 0.4108 ± 0.0000 | 0.6154 ± 0.0000 | 0.00% *(tau=1.01, full deferral)* |

* **Zero-Overlap Removal Reveals Clean OOD Signal:** Excluding the `94` overlapping host pairs (`5.54M` conflicting known flows) from training eliminated host-pair leakage and improved full-holdout OOD entropy AUROC compared to the Stage 2 overlap-contaminated baseline (**RF Binary: `0.8178 -> 0.9349`**; **LGBM Binary: `0.7807 -> 0.9265`**; **RF Multiclass: `0.9248 -> 0.9611`**, `46.49%` overall recall at 5% validation FPR).
* **Multi-Seed Audit Exposes Non-Reproducible GBDT Instability:** While `seed 42` LightGBM multiclass achieved `0.9852` MCC and `89.37%` automated coverage (`0.0447%` risk), `seed 13` and `seed 2024` collapsed under `class_weight="balanced"` (`MCC = 0.1703` and `0.2796`, error `49.1%–50.4%`, OOD AUROC `0.5000`, `0%` automation), yielding mean `MCC = 0.4784 ± 0.3611` — proving apparent single-seed performance on `seed 42` was not reproducible across seeds.
* **Cross-Dataset Transfer Is Weak (`NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2`, 2.39M Flows, 3 Seeds):** Zero-shot classification collapses (`MCC = 0.0161 ± 0.0105` RF, `0.0058 ± 0.0196` LightGBM). Mean predictive entropy still surges **`12.73×`** for Random Forest (`0.0410 -> 0.5222`) and **`4.90×`** for LightGBM (`0.0311 -> 0.1525`). However, Stage 3 validation-to-test covariate shift (`validation mean_PSI = 0.3065` vs `test mean_PSI = 0.0864`) pushed RF's 5% validation-FPR quantile to `0.6534` nats (near the `ln(2)=0.6931` ceiling), causing validation-derived threshold deferral on UNSW to drop from `78.1%` (Stage 2) to `4.05% ± 0.63%` — confirming that uncertainty elevation under shift is distinct from accurate classification or threshold stability.
* **Offline Batch-Inference CPU Efficiency (Windows 11, 8 logical cores, 7.65 GB RAM, 50k batch; excludes live NIC capture):** Preprocessing takes `1.52 µs/flow`; end-to-end (`preprocess + temp scale + entropy + MSP`) runs at **194.8k flows/s** (`5.13 µs`) for RF binary, **127.8k flows/s** (`7.83 µs`) for RF multiclass, **86.0k flows/s** (`11.62 µs`) for LightGBM binary, and **568.4k flows/s** (`1.76 µs`) for LogReg binary.

---

## 🔬 Core Scientific Findings (Including Limitations & Negative Results)

1. **Host-Pair Leakage Controls & Test Class-Coverage Caveat:** Approach A (`exclude_conflicting_known_flows`) achieves verifiable `0`-pair, `0`-flow overlap between known splits and `unknown_holdout`. Because unstratified host-pair grouping splits by unique pair count rather than stratified flow count, the untouched `1.21M` test split contains `0` `ransomware` flows, `2` `backdoor`, `6` `xss`, and `65` `mitm` flows; multiclass results therefore cannot support strong claims of generalization across every known attack family, and overall `Macro-F1` (`0.5672 ± 0.0336` RF) must not be interpreted as balanced performance across all attack classes.
2. **Calibration (H1):** Random Forest (`0.70% -> 0.50%` binary, `1.07% -> 0.31%` multiclass) and binary LightGBM (`0.40% -> 0.45%`) are naturally well-calibrated; linear Logistic Regression (`class_weight="balanced"`) remains heavily miscalibrated (`29.7% -> 37.4%` binary; `26.2% -> 39.5%` multiclass) because temperature scaling cannot correct linear decision-boundary distortion.
3. **In-Distribution Error Detection (H2):** Random Forest ranks mistakes cleanly across all seeds (**0.9801** binary entropy AUROC, catching `41.9%` in top 1% and `87.3%` in top 5% on seed 42; **0.9707** multiclass entropy AUROC / **0.9762** `1-MSP` AUROC, catching `90.6%` via `1-MSP` top 5% on seed 42).
4. **Tie-Safe Selective Deferral & Weighted Trust Negative Result (H4):** Complete tie-block evaluation on raw `MSP >= tau_val` automates `97.27%` (RF binary, `0.1315%` risk), `98.04%` (LightGBM binary, `0.2472%` risk), and `95.55%` (RF multiclass, `0.1091%` risk) safely across all 3 seeds while conservatively forcing full abstention (`tau_val = 1.01`, `0%` coverage) on miscalibrated linear models and diverged LightGBM seeds. Meanwhile, `weighted_trust_score` fixes `drift=0` (`drift.py` remains standalone) and fails to improve over raw `MSP` (`0.000292` vs `0.000279` AURC on multiclass RF).
5. **Implementation Scope:** All Stage 2 `seed 42` baseline outputs (`84` files, `492.14 MB`) are preserved with SHA-256 checksums in `outputs/archive_stage2_overlap_seed42/` (indexed by [`experiments/manifests/stage2_archive_manifest.json`](experiments/manifests/stage2_archive_manifest.json)); `evidence_log.py` remains an unintegrated unit-tested prototype outside the CLI runner.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    RAW["Raw NetFlow v2 Telemetry<br/>(16.94M NF-ToN-IoT-v2 / 2.39M NF-UNSW-NB15-v2)"] --> CLEAN["Shortcut Removal & Approach A Isolation<br/>(Drop IPV4_*, L4_*, TTL; exclude 5.54M conflicting known flows; 0 pair overlap)"]
    CLEAN --> PREPROC["Train-Only Preprocessing<br/>(Median Impute + Log1p Heavy-Tails + StandardScale; float32 chunked)"]
    PREPROC --> MODEL["Multi-Seed Classifiers (Seeds 42, 13, 2024)<br/>(Random Forest / LightGBM / LogReg; Binary & 8-Class)"]
    MODEL --> CALIB["Temperature Scaling Calibration<br/>(Bounded scalar T* on 0.48M Calib Flows)"]
    CALIB --> UNCERTAIN["Uncertainty Scoring<br/>(Entropy H(p), 1-MSP, Margin)"]
    UNCERTAIN --> POLICY{"Validation-Calibrated Gate<br/>(MSP >= tau_val on 1.67M Val Flows?)"}

    PREPROC -. "Standalone Diagnostic (drift=0 in gate)" .-> DRIFT["Covariate Drift Monitor<br/>(PSI / JS on Raw Features)"]
    MODEL -. "Offline Retrospective Curve Eval" .-> RETRO["Test Risk-Coverage Analysis<br/>(Tie-Aware AURC: 0.000279 RF-M 3-Seed Mean)"]

    POLICY -- "Accept (RF-M: 95.55% @ 0.1091% Risk)" --> AUTO["ACCEPT: Automated Decision<br/>(RF-B: 97.27% @ 0.1315% | LGBM-B: 98.04% @ 0.2472%)"]
    POLICY -- "Defer (MSP < tau_val; Full Defer LogReg/Diverged LGBM-M)" --> REVIEW["DEFER: Unknown OOD & Shift Alert<br/>(Zero-Overlap RF-M: 0.9611 AUROC | UNSW 12.73x Ent.)"]

    style RAW fill:#f8f9fa,stroke:#343a40
    style CLEAN fill:#e9ecef,stroke:#495057
    style PREPROC fill:#e2e3e5,stroke:#6c757d
    style MODEL fill:#cce5ff,stroke:#007bff
    style CALIB fill:#d4edda,stroke:#28a745
    style UNCERTAIN fill:#fff3cd,stroke:#ffc107
    style DRIFT fill:#fff7ed,stroke:#fd7e14,stroke-dasharray: 5 5
    style RETRO fill:#f8fafc,stroke:#64748b,stroke-dasharray: 5 5
    style POLICY fill:#d1ecf1,stroke:#17a2b8
    style AUTO fill:#d4edda,stroke:#28a745,font-weight:bold
    style REVIEW fill:#f8d7da,stroke:#dc3545,font-weight:bold
```

---

## 📂 Repository Structure

```
TRUST-DEF/
├── configs/                         # YAML benchmark configurations (seeds [42, 13, 2024], Approach A)
├── data/
│   ├── manifests/                   # Zero-overlap splits (splits_*.npz/.json) & 200k reservoir audit
│   └── processed/models/            # 18 trained model artifacts (.joblib) + .provenance.json sidecars
├── docs/                            # Audits, methodology, and Stage 3 results report
├── experiments/
│   ├── manifests/                   # Stage 2 archive manifest & Stage 3 multi-seed run_manifest.json
│   └── logs/                        # Full Stage 3 execution logs (stage3_training.log)
├── outputs/
│   ├── figures/                     # Camera-ready vector PDFs and 300 DPI PNGs (fig0 to fig6)
│   ├── tables/                      # Pre-compiled LaTeX table fragments (table1 to table7)
│   ├── metrics/                     # Serialized JSON exports + final_results_manifest.json
│   └── predictions/                 # Saved .npz prediction arrays across all 18 runs
├── paper/manuscript/                # IEEEtran LaTeX source (main.tex) + MANUSCRIPT.md
├── scripts/                         # Artifact generation, posthoc bootstrap audit, drift/robustness
├── src/trust_def/                   # Core framework package (zero-overlap splitting, provenance, etc.)
└── tests/                           # 70 unit & integration tests (zero-overlap, tie-aware policy, reservoir, provenance)
```

---

## 📊 Publication Artifacts Preview

| Figure | Description | Vector PDF | High-Res PNG |
|---|---|---|---|
| **Figure 0** | Stage 3 Zero-Overlap Multi-Seed Architecture & Deferral Gate | [`fig0.pdf`](outputs/figures/fig0_architecture_pipeline.pdf) | [`fig0.png`](outputs/figures/fig0_architecture_pipeline.png) |
| **Figure 1** | Reliability Diagrams Before vs. After Temperature Scaling (`seed 42`) | [`fig1.pdf`](outputs/figures/fig1_reliability_diagrams.pdf) | [`fig1.png`](outputs/figures/fig1_reliability_diagrams.png) |
| **Figure 2** | Model Error Detection AUROC via Predictive Uncertainty (`seed 42`) | [`fig2.pdf`](outputs/figures/fig2_error_detection_auroc.pdf) | [`fig2.png`](outputs/figures/fig2_error_detection_auroc.png) |
| **Figure 3** | Zero-Overlap Held-Out Attack Separation Across 1.40M Flows (`seed 42`) | [`fig3.pdf`](outputs/figures/fig3_unknown_attacks.pdf) | [`fig3.png`](outputs/figures/fig3_unknown_attacks.png) |
| **Figure 4** | Selective Prediction Risk–Coverage Trade-Off Curves (`seed 42`) | [`fig4.pdf`](outputs/figures/fig4_risk_coverage.pdf) | [`fig4.png`](outputs/figures/fig4_risk_coverage.png) |
| **Figure 5** | Cross-Dataset Predictive Entropy Shift (`12.49x` RF / `4.66x` LGBM on `seed 42`) | [`fig5.pdf`](outputs/figures/fig5_cross_dataset_entropy.pdf) | [`fig5.png`](outputs/figures/fig5_cross_dataset_entropy.png) |
| **Figure 6** | Normalized 8-Class Multiclass Confusion Matrix (`seed 42`) | [`fig6.pdf`](outputs/figures/fig6_confusion_matrix.pdf) | [`fig6.png`](outputs/figures/fig6_confusion_matrix.png) |

---

## ⚡ Quick Start & Reproduction

```bash
# 1. Verify the 70 automated tests
pytest -q

# 2. Run zero-overlap splitting and core pipeline stages
python -m trust_def.run audit --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run split --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run train --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run evaluate --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run calibrate --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run uncertainty --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run unknown --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run riskcoverage --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run ablation --config configs/nf_ton_iot_v2.yaml
python scripts/run_windows_drift_robustness.py
python scripts/posthoc_windows_audit.py
python scripts/generate_architecture_diagram.py
python scripts/generate_publication_artifacts.py
```

---

## 📄 License
Licensed under [`LICENSE`](LICENSE). Dataset access is governed by the University of Queensland academic research terms.
