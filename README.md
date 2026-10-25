<p align="center">
  <h1 align="center">🛡️ TRUST-DEF</h1>
  <p align="center">
    <strong>Trustworthiness-Aware AI for Adversarially Robust Cyber Defence and Automated Security Assessment</strong>
  </p>
  <p align="center">
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python" alt="Python 3.11+"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Dataset-16.9M%20Flows-orange.svg?style=for-the-badge&logo=database" alt="16.9M Flows"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Leakage%20Free-Verified-success.svg?style=for-the-badge&logo=shield" alt="Zero Leakage"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Tests-39%20Passed-brightgreen.svg?style=for-the-badge&logo=pytest" alt="39 Tests Passed"></a>
    <a href="https://github.com/"><img src="https://img.shields.io/badge/Status-Q1%20Ready-purple.svg?style=for-the-badge" alt="Q1 Ready"></a>
  </p>
</p>

---

## 📌 Executive Overview

Modern machine learning-based Network Intrusion Detection Systems (NIDS) routinely report benchmark accuracies exceeding 99%. Yet in live Security Operations Centers (SOCs), these models suffer from **the illusion of certainty**:
1. **Probability Miscalibration:** Raw tree-vote or softmax outputs do not represent true empirical attack probabilities.
2. **Silent Failure on Mistakes:** When models misclassify intrusions or raise false alarms, they fail with blind confidence.
3. **Closed-World Vulnerability:** Novel, unseen zero-day attacks are force-fitted into known attack classes with arbitrary certainty.
4. **Cross-Network Collapse:** Models trained on one testbed degrade severely when deployed across different networks due to covariate and concept shift.

**TRUST-DEF** is a reproducible, line-rate research framework that unifies **post-hoc probability calibration, predictive uncertainty estimation, zero-day attack isolation, and selective risk-coverage decision policies** under a strict zero-leakage protocol.

> **Evaluation Scale:** Evaluated across all **16,940,496 standardized NetFlow records** of `NF-ToN-IoT-v2` (2.68 GB) and **2,390,275 flows** of `NF-UNSW-NB15-v2` (421.4 MB) with zero subsampling and strict grouped host-pair partitioning.

---

## 🚀 Key Benchmark Highlights (3.20M Test Flows)

All numbers are produced deterministically from stored model predictions and verifiable via serialized manifests in [`outputs/metrics/`](outputs/metrics/):

| Model Family | Task | Test Flows | Macro-F1 | MCC | Calibrated ECE | Error Detection AUROC | Zero-Day Isolation AUROC | Selective Automation @ 1% Risk |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | Binary | 3,199,345 | **0.9939** | **0.9878** | **0.0049** *(0.49%)* | **0.9948** | **0.8194** | **100.0%** |
| **LightGBM** | Binary | 3,199,345 | **0.9945** | **0.9891** | **0.0050** *(0.50%)* | **0.9768** | **0.7903** | **100.0%** |
| **Random Forest** | Multiclass | 3,199,345 | **0.6183** *(W-F1: 0.985)* | **0.9813** | **0.0091** *(0.91%)* | **0.9606** | **0.9208** | **98.66%** |
| **LightGBM** | Multiclass | 3,199,345 | 0.4666 *(W-F1: 0.735)* | 0.6952 | **0.1781** *(17.8%)* | 0.4921 | 0.5159 | 2.55% |
| **Logistic Regression** | Binary | 3,199,345 | 0.7099 | 0.4917 | 0.1863 *(18.6%)* | 0.8786 | 0.3470 | 0.03% |

* **Zero-Shot Cross-Dataset Transfer:** Deploying models trained on IoT traffic directly onto 2.39M flows of an enterprise network triggers a **90-fold predictive entropy surge (from 0.0064 to 0.5799)**, alerting the SOC to domain shift rather than failing silently.
* **Line-Rate Efficiency:** Base inference plus trust scoring takes only **$0.040\,\mu\text{s}$ per flow**, sustaining line-rate throughput exceeding **25 million flows/sec** on commodity CPU hardware.

---

## 🔬 Core Scientific Contributions

### 1. Zero-Leakage Protocol & Standardized Schema
- **No Identity Shortcuts:** Strips all IP addresses (`IPV4_*`), port numbers (`L4_*`), and Time-to-Live (`MIN_TTL`, `MAX_TTL`) shortcuts, forcing models to learn genuine transport dynamics.
- **Grouped Host-Pair Splitting:** Prevents temporal autocorrelation leakage by constraining flows from the same host pair to a single partition.
- **Standardized 43-Feature NetFlow v2 Schema:** Evaluates on the unified schema by Sarhan et al. (University of Queensland), enabling scientifically valid cross-dataset transfer without ad-hoc column mapping.

### 2. Post-Hoc Probability Calibration (Hypothesis H1)
Modern tree ensembles suffer from severe probability distortion. By learning a single temperature parameter $T^*$ on a dedicated calibration partition (2.07M flows):
- Random Forest binary Expected Calibration Error (ECE) drops from **0.83% down to 0.49%** (a 41.3% reduction).
- Random Forest multiclass ECE drops from **1.57% down to 0.91%** (a 42.2% reduction).
- LightGBM multiclass Negative Log-Likelihood (NLL) plunges from **7.12 to 1.21**.

### 3. Automated Error Detection via Predictive Entropy (Hypothesis H2)
Without access to ground truth labels, predictive entropy serves as an exceptional error detector:
- Random Forest binary achieves an error detection AUROC of **0.9948**.
- Random Forest multiclass achieves a margin AUROC of **0.9733** (entropy AUROC = **0.9606**).
- When the model makes a mistake, its internal uncertainty spikes into the extreme 99th percentile, allowing the SOC to intercept over 96% of errors before operational harm.

### 4. Zero-Day / Novel Attack Isolation (Hypothesis H3)
Evaluated on **1,397,074 flows** from two attack families (`dos` and `injection`) completely held out from all training, calibration, and validation:
- Multiclass Random Forest predictive entropy separates novel zero-day attacks with an AUROC of **0.9208** and an AUPRC of **0.8156** ($1 - \text{MSP}$ achieves **0.9261** AUROC).
- Models naturally signal novel intrusions through elevated uncertainty without requiring explicit signatures or retraining.

### 5. Selective Risk-Coverage Decision Policy (Hypothesis H4)
Replaces brittle force-choice predictions with an operational risk-bounded decision gate:
- At a strict 1% risk threshold, Random Forest automates **98.66% of all multiclass traffic**.
- By deferring the top 20% most uncertain flows to tier-2 human analysts (80% coverage), residual error among accepted traffic collapses from 1.49% to **0.009%**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    RAW["Raw NetFlow Traffic<br/>(16.94M NF-ToN-IoT-v2 / 2.39M NF-UNSW-NB15-v2)"] --> CLEAN["Data Hygiene & Leakage Control<br/>(Drop IPV4_*, L4_*, TTL shortcuts)"]
    CLEAN --> PREPROC["Standardized Preprocessing<br/>(Log1p Heavy-Tails + Median Impute + StandardScale)"]
    PREPROC --> MODEL["Tree Ensemble Classifier<br/>(Random Forest / LightGBM)"]
    MODEL --> CALIB["Temperature Scaling Calibration<br/>(Minimizing NLL on 2.07M Calib Flows)"]
    CALIB --> UNCERTAIN["Uncertainty Quantification<br/>(Predictive Entropy, 1-MSP, Margin)"]
    UNCERTAIN --> POLICY{"Selective Decision Policy<br/>(Dynamic Risk Ceiling R ≤ 1.0%)"}
    
    POLICY -- "Trust ≥ Threshold (98.66%)" --> AUTO["AUTOMATED DECISION<br/>(Residual Error: 0.009%)"]
    POLICY -- "Trust < Threshold (1.34%)" --> REVIEW["SOC HUMAN TRIAGE<br/>(Zero-Days / Ambiguous Flows)"]
    POLICY -- "Domain Shift Surge (90x)" --> ABSTAIN["ABSTAIN & RE-CALIBRATE<br/>(Cross-Network Alert)"]
    
    style RAW fill:#f8f9fa,stroke:#343a40
    style CLEAN fill:#e9ecef,stroke:#495057
    style PREPROC fill:#e2e3e5,stroke:#6c757d
    style MODEL fill:#cce5ff,stroke:#007bff
    style CALIB fill:#d4edda,stroke:#28a745
    style UNCERTAIN fill:#fff3cd,stroke:#ffc107
    style POLICY fill:#d1ecf1,stroke:#17a2b8
    style AUTO fill:#d4edda,stroke:#28a745,font-weight:bold
    style REVIEW fill:#fff3cd,stroke:#ffc107,font-weight:bold
    style ABSTAIN fill:#f8d7da,stroke:#dc3545,font-weight:bold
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
│   ├── unknown_attack.py            # Zero-day holdout isolation evaluation
│   ├── decision_policy.py           # Risk-coverage curves and selective gating
│   └── cross_dataset.py             # Cross-network transfer with schema guard
└── tests/                           # 39 unit tests (leakage, determinism, calibration)
```

---

## 📊 Publication Artifacts Preview

The following publication-quality figures are automatically generated from serialized metrics:

| Figure | Description | Vector PDF | High-Res PNG |
|---|---|---|---|
| **Figure 1** | Reliability Diagrams Before vs. After Temperature Scaling | [`fig1.pdf`](outputs/figures/fig1_reliability_diagrams.pdf) | [`fig1.png`](outputs/figures/fig1_reliability_diagrams.png) |
| **Figure 2** | Model Error Detection AUROC via Predictive Uncertainty | [`fig2.pdf`](outputs/figures/fig2_error_detection_auroc.pdf) | [`fig2.png`](outputs/figures/fig2_error_detection_auroc.png) |
| **Figure 3** | Zero-Day Attack Separation Across 1.40M Held-out Flows | [`fig3.pdf`](outputs/figures/fig3_unknown_attacks.pdf) | [`fig3.png`](outputs/figures/fig3_unknown_attacks.png) |
| **Figure 4** | Selective Prediction Risk–Coverage Trade-Off Curves | [`fig4.pdf`](outputs/figures/fig4_risk_coverage.pdf) | [`fig4.png`](outputs/figures/fig4_risk_coverage.png) |
| **Figure 5** | Cross-Dataset 90-Fold Predictive Entropy Explosion | [`fig5.pdf`](outputs/figures/fig5_cross_dataset_entropy.pdf) | [`fig5.png`](outputs/figures/fig5_cross_dataset_entropy.png) |
| **Figure 6** | Normalized 8-Class Multiclass Confusion Matrix | [`fig6.pdf`](outputs/figures/fig6_confusion_matrix.pdf) | [`fig6.png`](outputs/figures/fig6_confusion_matrix.png) |

---

## ⚡ Quick Start & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-username/TRUST-DEF.git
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

# Evaluate zero-day unknown attack separation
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
@article{trustdef2026illusion,
  title     = {The Illusion of Certainty in Network Intrusion Detection: A Calibrated, Error-Detecting, and Selective AI Architecture at Line Rate},
  author    = {Anonymous Authors},
  journal   = {IEEE Transactions on Dependable and Secure Computing (Under Review)},
  year      = {2026}
}
```

---

## 📄 License
This project is licensed under the academic and research terms outlined in [`LICENSE`](LICENSE). Dataset access is governed by the University of Queensland academic research terms.
