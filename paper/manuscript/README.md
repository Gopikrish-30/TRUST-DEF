# TRUST-DEF Research Manuscript

This directory contains the camera-ready scientific manuscript submitted for Q1 journal publication.

## Target Venues
- **IEEE Transactions on Dependable and Secure Computing (TDSC)**
- **IEEE Internet of Things Journal (IoT-J)**
- **Computers & Security (COSE, Elsevier)**

---

## Directory Structure
- `main.tex`: Primary LaTeX manuscript incorporating all sections, equations, citations, figures, and tables.
- `references.bib`: Authoritative BibTeX citations.
- `../../outputs/figures/`: High-resolution figures (`.pdf` vector and `.png` 300 DPI) generated from full-scale experimental metrics:
  - `fig1_reliability_diagrams.pdf`: Reliability curves before vs. after temperature scaling.
  - `fig2_error_detection_auroc.pdf`: Model error detection AUROC via predictive entropy.
  - `fig3_unknown_attacks.pdf`: Zero-day attack isolation across 1.40M held-out flows.
  - `fig4_risk_coverage.pdf`: Selective prediction risk-coverage curves.
  - `fig5_cross_dataset_entropy.pdf`: Domain shift 90-fold entropy explosion.
  - `fig6_confusion_matrix.pdf`: 8-class normalized confusion matrix.
- `../../outputs/tables/`: Pre-compiled LaTeX table fragments:
  - `table1_dataset_splits.tex`: Partition distribution of 16.94M flows.
  - `table2_baseline_detection.tex`: Baseline discrimination metrics.
  - `table3_calibration_metrics.tex`: ECE, Brier score, and NLL before vs. after scaling.
  - `table5_ablation_study.tex`: Complete 5-stage ablation study.
  - `table6_cross_dataset.tex`: Cross-dataset transfer metrics on 2.39M flows.
  - `table7_efficiency_latency.tex`: Computational throughput and latency overhead.

---

## Compilation Instructions

### Local Compilation (LaTeX / TeX Live / MiKTeX)
```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

### Overleaf Compilation
1. Zip the `paper/manuscript` folder along with `outputs/figures/` and `outputs/tables/`.
2. Upload the zip file into a new Overleaf project.
3. Select `pdfLaTeX` as the compiler and click **Recompile**.
