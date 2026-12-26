<p align="center">
  <h1 align="center">🛡️ TRUST-DEF</h1>
  <p align="center">
    <strong>Leakage-Aware Trustworthiness Evaluation for NetFlow-Based Network Intrusion Detection</strong>
  </p>
  <p align="center">
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python" alt="Python 3.11+"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Dataset-16.9M%20Flows-orange.svg?style=for-the-badge&logo=database" alt="16.9M Flows"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Leakage%20Free-Verified-success.svg?style=for-the-badge&logo=shield" alt="Zero Leakage"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Tests-39%20Passed-brightgreen.svg?style=for-the-badge&logo=pytest" alt="39 Tests Passed"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Provenance-Single%20Machine%20Verified-blue.svg?style=for-the-badge" alt="Verified Provenance"></a>
  </p>
</p>

---

## 📌 Executive Overview

Modern machine learning-based Network Intrusion Detection Systems (NIDS) routinely report benchmark accuracies exceeding 99%. Yet in live Security Operations Centers (SOCs), these models suffer from **the illusion of certainty**:
1. **Probability Miscalibration:** Raw tree-vote or softmax outputs do not represent true empirical attack probabilities.
2. **Silent Failure on Mistakes:** When models misclassify intrusions or raise false alarms, they fail with blind confidence.
3. **Closed-World Vulnerability:** Novel, unseen attack families are force-fitted into known attack classes with arbitrary certainty.
4. **Cross-Network Collapse:** Models trained on one testbed degrade severely when deployed across different networks due to covariate and concept shift.

**TRUST-DEF** is a reproducible research framework that evaluates **post-hoc probability calibration, predictive uncertainty estimation, held-out attack isolation, and selective risk-coverage decision policies** under a strict zero-leakage protocol.

> **Evaluation Scale:** Evaluated across all **16,940,496 standardized NetFlow records** of `NF-ToN-IoT-v2` (2.68 GB) and **2,390,275 flows** of `NF-UNSW-NB15-v2` (421.4 MB) with zero subsampling and strict grouped host-pair partitioning.

> **Branch `neurocomputing-v2` Update:** Adds **Stage 3 `Approach A`** zero-overlap splitting (verified row-for-row against `6,635,735` train / `1,214,730` test / `5,543,314` excluded), **Extended Calibration** (Temperature, Isotonic, Beta, Dirichlet), **Conformal Risk Control & LAC/Mondrian/APS sets**, **DeLong/McNemar/Algorithm 3 bootstrap**, **`MahalanobisOOD` + `DriftAwareGate`** (`0.9506` AUROC on UNSW shift; lifts deferral from `5.15% → 86.17%`), **`FT-Transformer` + Evidential Dirichlet + Deep Ensemble**, and **Contrastive `Flow–Text CLIP`** (`+0.055` Cosine OOD AUROC over no-text prototype control, with 3-template paraphrase sensitivity). See [`docs/NEUROCOMPUTING_V2_RUNBOOK.md`](docs/NEUROCOMPUTING_V2_RUNBOOK.md), [`outputs/metrics/option2_results_NF-ToN-IoT-v2.json`](outputs/metrics/option2_results_NF-ToN-IoT-v2.json), and [`paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md`](paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md). **47/47 tests passing.**

---

## 🚀 Key Benchmark Highlights (3.20M Test Flows)

All numbers are produced deterministically from stored model predictions and verifiable via serialized manifests in [`outputs/metrics/`](outputs/metrics/):

| Model Family | Task | Test Flows | Macro-F1 | MCC | Calibrated ECE | Error Detection AUROC | Held-Out Isolation AUROC | Selective Automation @ 1% Risk |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | Binary | 3,199,345 | **0.9939** | **0.9878** | **0.0049** *(0.49%)* | **0.9948** | **0.8194** | **100.0%** |
| **LightGBM** | Binary | 3,199,345 | **0.9945** | **0.9891** | **0.0050** *(0.50%)* | **0.9768** | **0.7903** | **100.0%** |
| **Random Forest** | Multiclass | 3,199,345 | **0.6183** *(W-F1: 0.985)* | **0.9813** | **0.0091** *(0.91%)* | **0.9606** | **0.9208** | **98.66%** |
| **LightGBM** | Multiclass | 3,199,345 | 0.4666 *(W-F1: 0.735)* | 0.6952 | **0.1781** *(17.8%)* | 0.4921 | 0.5159 | 2.55% |
| **Logistic Regression** | Binary | 3,199,345 | 0.7099 | 0.4917 | 0.1863 *(18.6%)* | 0.8786 | 0.3470 | 0.03% |

* **Zero-Shot Cross-Dataset Transfer (`NF-ToN-IoT-v2 → NF-UNSW-NB15-v2`):** Deploying models trained on IoT traffic directly onto 2.39M flows of an enterprise network causes classification to collapse (`MCC ≈ 0`), while triggering a **14.2× predictive entropy surge for Random Forest (`0.0408 → 0.5799`, deferring 78.1% of foreign flows)** and **6.5× for LightGBM (`0.0355 → 0.2316`, deferring 27.2% with 6× higher error rate on deferred traffic)**.
* **Offline Batch-Inference CPU Efficiency (Windows 11, 8 logical cores, 7.65 GB usable RAM, 50k batch; excludes live packet capture or SOC integration):** Including preprocessing, temperature scaling, and entropy scoring, pipeline throughput is **106k–143k flows/sec** (`9.42 µs` binary / `7.00 µs` multiclass) for Random Forest, **61.7k flows/sec** (`16.20 µs`) for LightGBM binary, and **355k flows/sec** (`2.82 µs`) for Logistic Regression binary.

---

## 🔬 Core Scientific Findings (Including Negative Results)

### 1. Zero-Leakage Protocol & Standardized Schema
- **No Identity Shortcuts:** Strips all IP addresses (`IPV4_*`), port numbers (`L4_*`), and Time-to-Live (`MIN_TTL`, `MAX_TTL`) shortcuts, forcing models to learn transport dynamics.
- **Grouped Host-Pair Splitting:** Constrains flows from the same `(src_ip, dst_ip)` host pair (`31,645` pairs total) to a single partition. Because splitting by group count rather than flow count yielded skewed partition sizes (`validation` 6.16%, `test` 18.89%), `500`-replicate host-pair cluster bootstrap 95% CIs are reported in `outputs/metrics/posthoc_windows_audit.json`.
- **Standardized 43-Feature NetFlow v2 Schema:** Evaluates on the unified schema by Sarhan et al. (University of Queensland), enabling valid cross-dataset transfer without ad-hoc column mapping.

### 2. Post-Hoc Probability Calibration (Hypothesis H1)
Learning a single scalar temperature $T^*$ on the dedicated calibration partition (`2.07M` flows):
- Binary Random Forest and LightGBM are already well-calibrated before scaling (`0.83%` and `0.69%` ECE); temperature scaling yields modest gains (**`0.49%`** and **`0.50%`** ECE).
- Multiclass Random Forest ECE drops from **`1.57%` to `0.91%`**.
- Multiclass LightGBM with `class_weight="balanced"` under >1000:1 imbalance suffers severe overconfidence (`25.78%` ECE, NLL `7.12`, error `25.97%`); scaling (`T=6.43`) drops NLL to `1.21` and ECE to `17.81%` without fixing its poor discrimination.

### 3. Automated Error Detection via Predictive Entropy (Hypothesis H2)
Without access to ground-truth labels, uncertainty strongly separates errors from correct predictions on `3.20M` test flows:
- Random Forest binary achieves error-detection AUROC **`0.9948`** (`95% CI [0.984, 0.997]`), catching **`90.8%`** of all errors in the top `1%` most uncertain flows and **`98.3%`** in the top `5%`.
- Random Forest multiclass achieves **`0.9733`** margin AUROC (`0.9606` entropy AUROC), with `1−MSP` catching **`81.1%`** of errors in the top `5%`.

### 4. Held-Out Attack Family Isolation (Hypothesis H3)
Evaluated on **`1,397,074` flows** (`256` host pairs) from two held-out attack families (`dos`: `712,609`; `injection`: `684,465`) excluded from training, calibration, and validation:
- Multiclass Random Forest ranks held-out flows with AUROC **`0.9208`** (entropy) / **`0.9261`** (`1−MSP`), driven strongly by `injection` (`44.5%` recall at the 5% validation FPR threshold, `75.5%` at oracle 5% test FPR), whereas `dos` blends into known classes (`10.1%` missed as `Benign`, `72.9%` mapped to `mitm`, `4.4%–13.2%` flagged at validation threshold).
- Overall recall at the validation 5%-FPR threshold is modest (`12%–29%`) because class-mix shift between validation (`53.1%` Benign) and test (`18.4%` Benign) shifted the realised test FPR to `0.3%–2.0%`.
- **Host-pair overlap audit:** Because held-out attack rows are removed before group splitting of known classes, `94` of the `256` held-out host pairs (`1,352,794` flows, `96.83%`) also appear in known partitions (`train`: `62`, `calibration`: `8`, `validation`: `13`, `test`: `11`). Evaluating strictly on the **`162` disjoint pairs (`44,280` flows, `3.17%`)** confirms that entropy separation does not rely on leaked host pairs: multiclass Random Forest reaches **`0.9469`** entropy AUROC (`0.2812` AUPRC) and binary Random Forest reaches **`0.9891`** entropy AUROC (`0.4416` AUPRC; lower AUPRC reflects the `1.37%` disjoint base rate).

### 5. Selective Risk-Coverage Decision Policy (Hypothesis H4)
- **Retrospective test-curve bound:** Across the test risk–coverage curve (`coverage_at_risk`), multiclass Random Forest can automate up to **`98.66%`** of traffic (`AURC = 0.000570`) while staying under a `1%` error ceiling; deferring the top `20%` most uncertain flows (`80%` coverage) reduces residual error from `1.49%` to **`0.0092%`**.
- **Untouched validation-calibrated gate (`ACCEPT` vs. `DEFER`):** Calibrating the `≤1%` risk threshold strictly on validation (`τ_val = 0.825032`, `87.32%` validation coverage) and applying it untouched to the `3.20M` test set automates **`95.20%`** of traffic at **`0.307%` (`0.00307`) test risk** (`99.56%` at `0.176%` risk for binary RF; `99.89%` at `0.289%` risk for binary LightGBM).
- **Negative finding on composite score & drift decoupling:** `drift.py` is implemented as a standalone covariate-monitoring module, whereas `weighted_trust_score` in `decision_policy.py` sets `drift=0` and `ood=1−MSP` and performs equivalently or slightly worse than raw `MSP` (`0.000606` vs. `0.000570` on multiclass RF).
- **Scope notes:** Full-scale Windows runs use `seed 42` with 500-replicate host-pair cluster bootstrap 95% CIs (not multi-seed averages); `evidence_log.py` is a unit-tested SHA-256 hash-chain prototype not invoked by the main CLI; and throughput benchmarks measure offline 50k-flow batch inference rather than live packet capture.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    RAW["Raw NetFlow v2 Traffic<br/>(16.94M NF-ToN-IoT-v2 / 2.39M NF-UNSW-NB15-v2)"] --> CLEAN["Data Hygiene & Leakage Control<br/>(Drop IPV4_*, L4_*, TTL shortcuts)"]
    CLEAN --> PREPROC["Train-Only Preprocessing<br/>(Log1p Heavy-Tails + Median Impute + StandardScale)"]
    PREPROC --> MODEL["Baseline Classifiers<br/>(Random Forest / LightGBM / LogReg)"]
    MODEL --> CALIB["Temperature Scaling Calibration<br/>(Bounded scalar T* on 2.07M Calib Flows)"]
    CALIB --> UNCERTAIN["Uncertainty & Drift Signals<br/>(Entropy, 1-MSP, Margin + PSI / JS)"]
    UNCERTAIN --> POLICY{"2-Way Selective Deferral Gate<br/>(Confidence >= tau?)"}
    
    POLICY -- "Accept (98.66% @ 1% Risk)" --> AUTO["ACCEPT: AUTOMATED DECISION<br/>(0.0092% Error @ 80% Coverage)"]
    POLICY -- "Defer (High Uncertainty)" --> REVIEW["DEFER: ANALYST REVIEW / SHIFT ALERT<br/>(98.3% Errors in Top 5% | 14.2x UNSW Surge)"]
    
    style RAW fill:#f8f9fa,stroke:#343a40
    style CLEAN fill:#e9ecef,stroke:#495057
    style PREPROC fill:#e2e3e5,stroke:#6c757d
    style MODEL fill:#cce5ff,stroke:#007bff
    style CALIB fill:#d4edda,stroke:#28a745
    style UNCERTAIN fill:#fff3cd,stroke:#ffc107
    style POLICY fill:#d1ecf1,stroke:#17a2b8
    style AUTO fill:#d4edda,stroke:#28a745,font-weight:bold
    style REVIEW fill:#f8d7da,stroke:#dc3545,font-weight:bold
```

---

## 📂 Repository Structure

```
TRUST-DEF/
├── configs/                         # YAML benchmark configurations
│   ├── nf_ton_iot_v2.yaml           # Primary 16.94M dataset full configuration
│   └── nf_unsw_nb15_v2.yaml         # Target 2.39M cross-dataset transfer configuration
├── data/
│   ├── raw/                         # Raw CSV datasets (BagIt provenance preserved)
│   ├── manifests/                   # Deterministic split manifests (splits_*.npz)
│   └── processed/models/            # Trained model artifacts and preprocessing pipelines
├── docs/                            # In-depth technical documentation
│   ├── training_and_results_report.md  # Complete Master Results & Proofs Report
│   ├── research_overview.md         # Problem, novelty, and research design
│   ├── setup_and_training.md        # Hardware setup, installation, and memory tuning
│   ├── data_dictionary.md           # NetFlow v2 schema and feature dictionary
│   └── threat_model.md              # Scope, threat model, and claim-bounding caveats
├── experiments/                     # Experiment tracking manifests & execution logs
│   ├── manifests/run_manifest.json  # Full quantitative summary of all models & partitions
│   └── logs/full_pipeline_execution.log # Complete timestamped timeline execution log
├── outputs/                         # Serialized experimental outputs (reproducible)
│   ├── figures/                     # Camera-ready vector PDFs and 300 DPI PNGs (fig1 to fig6)
│   ├── tables/                      # Pre-compiled LaTeX table fragments (table1 to table7)
│   ├── metrics/                     # Detailed JSON exports (detection, calibration, etc.)
│   └── predictions/                 # Per-model partition probability arrays (.npz)
├── paper/manuscript/                # Publication manuscript package
│   ├── main.tex                     # Camera-ready IEEE Transactions LaTeX source
│   ├── references.bib               # Complete BibTeX bibliography
│   └── MANUSCRIPT.md                # Full readable Markdown manuscript
├── scripts/                         # Helper scripts
│   └── generate_publication_artifacts.py # Generates figures and LaTeX tables from JSONs
├── src/trust_def/                   # Core modular framework package
│   ├── splitting.py                 # Leakage-free grouped host-pair splitting
│   ├── preprocessing.py             # Fit-on-train transformer pipeline
│   ├── train_baselines.py           # Model training and prediction serialization
│   ├── calibration.py               # Post-hoc temperature scaling
│   ├── uncertainty.py               # Predictive entropy, MSP, and margin estimators
│   ├── unknown_attack.py            # Held-out attack isolation evaluation
│   ├── decision_policy.py           # Risk-coverage curves and selective gating
│   └── cross_dataset.py             # Cross-network transfer with schema guard
└── tests/                           # 39 unit tests (leakage, determinism, calibration)
```

---

## 📊 Publication Artifacts Preview

The following publication-quality figures are automatically generated from serialized metrics:

| Figure | Description | Vector PDF | High-Res PNG |
|---|---|---|---|
| **Figure 0** | End-to-End Methodology & Selective Deferral Pipeline | [`fig0.pdf`](outputs/figures/fig0_architecture_pipeline.pdf) | [`fig0.png`](outputs/figures/fig0_architecture_pipeline.png) |
| **Figure 1** | Reliability Diagrams Before vs. After Temperature Scaling | [`fig1.pdf`](outputs/figures/fig1_reliability_diagrams.pdf) | [`fig1.png`](outputs/figures/fig1_reliability_diagrams.png) |
| **Figure 2** | Model Error Detection AUROC via Predictive Uncertainty | [`fig2.pdf`](outputs/figures/fig2_error_detection_auroc.pdf) | [`fig2.png`](outputs/figures/fig2_error_detection_auroc.png) |
| **Figure 3** | Held-Out Attack Separation Across 1.40M Flows | [`fig3.pdf`](outputs/figures/fig3_unknown_attacks.pdf) | [`fig3.png`](outputs/figures/fig3_unknown_attacks.png) |
| **Figure 4** | Selective Prediction Risk–Coverage Trade-Off Curves | [`fig4.pdf`](outputs/figures/fig4_risk_coverage.pdf) | [`fig4.png`](outputs/figures/fig4_risk_coverage.png) |
| **Figure 5** | Cross-Dataset Predictive Entropy Shift (14.2x RF / 6.5x LGBM) | [`fig5.pdf`](outputs/figures/fig5_cross_dataset_entropy.pdf) | [`fig5.png`](outputs/figures/fig5_cross_dataset_entropy.png) |
| **Figure 6** | Normalized 8-Class Multiclass Confusion Matrix | [`fig6.pdf`](outputs/figures/fig6_confusion_matrix.pdf) | [`fig6.png`](outputs/figures/fig6_confusion_matrix.png) |

---

## ⚡ Quick Start & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/Gopikrish-30/TRUST-DEF.git
cd TRUST-DEF

# Set up Python virtual environment (Python 3.11 recommended)
python -m venv .venv

# Activate on Linux/macOS:
source .venv/bin/activate
# Activate on Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Install package in editable mode with requirements
pip install --upgrade pip
pip install -e . -r requirements.txt
```

### 2. Verify Suite Integrity
```bash
# Run the 39 unit tests (leakage prevention, determinism, calibration)
pytest -q
```

### 3. Run Pipeline Stages
You can execute the entire pipeline or individual modular stages:

```bash
# Run data audit
python -m trust_def.run audit --config configs/nf_ton_iot_v2.yaml

# Create leakage-free grouped splits
python -m trust_def.run split --config configs/nf_ton_iot_v2.yaml

# Train models and serialize predictions
python -m trust_def.run train --config configs/nf_ton_iot_v2.yaml

# Evaluate baseline detection metrics
python -m trust_def.run evaluate --config configs/nf_ton_iot_v2.yaml

# Run post-hoc probability calibration
python -m trust_def.run calibrate --config configs/nf_ton_iot_v2.yaml

# Evaluate predictive uncertainty error detection
python -m trust_def.run uncertainty --config configs/nf_ton_iot_v2.yaml

# Evaluate held-out attack family separation
python -m trust_def.run unknown --config configs/nf_ton_iot_v2.yaml

# Evaluate selective prediction risk-coverage
python -m trust_def.run riskcoverage --config configs/nf_ton_iot_v2.yaml

# Evaluate zero-shot cross-dataset transfer
python -m trust_def.run crossdataset --config configs/nf_ton_iot_v2.yaml \
    --target-config configs/nf_unsw_nb15_v2.yaml --model random_forest --task binary

# Build the unified ablation table
python -m trust_def.run ablation --config configs/nf_ton_iot_v2.yaml

# Generate all camera-ready publication figures and LaTeX tables
python scripts/generate_publication_artifacts.py
```

---

## 📖 Citation

If you use TRUST-DEF in your academic research, please cite our manuscript:

```bibtex
@misc{trustdef2026evaluation,
  title  = {TRUST-DEF: Leakage-Aware Trustworthiness Evaluation for NetFlow Network Intrusion Detection},
  author = {TRUST-DEF Authors},
  year   = {2026},
  note   = {Working research framework and manuscript draft; see RUN_PROVENANCE.md}
}
```

---

## 📄 License
This project is licensed under the academic and research terms outlined in [`LICENSE`](LICENSE). Dataset access is governed by the University of Queensland academic research terms.
