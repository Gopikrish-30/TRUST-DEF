# TRUST-DEF Experiments Registry & Tracking

This directory maintains the experimental tracking records, parameter configurations, and execution logs for the **TRUST-DEF** benchmark.

---

## Directory Organization

```
experiments/
├── configs/
│   ├── nf_ton_iot_v2_full.yaml         # Complete 16.94M primary benchmark configuration
│   └── nf_unsw_nb15_v2_transfer.yaml   # 2.39M cross-dataset transfer target configuration
├── manifests/
│   ├── run_manifest.json               # Quantitative summary of all 6 models, partitions & key metrics
│   └── pipeline_registry.json          # Complete 11-phase registry mapping code to verified artifacts
├── logs/
│   └── full_pipeline_execution.log     # Detailed timeline log of all experimental executions
└── README.md                           # This documentation file
```

---

## Connected Artifacts

- **Model Weights & Transformers:** Stored in [`data/processed/models/`](../../data/processed/models/)
- **Probability Vectors (.npz):** Stored in [`outputs/predictions/`](../../outputs/predictions/)
- **Detailed JSON Metric Exports:** Stored in [`outputs/metrics/`](../../outputs/metrics/)
- **Publication Figures (PDF/PNG):** Stored in [`outputs/figures/`](../../outputs/figures/)
- **Camera-Ready LaTeX Tables:** Stored in [`outputs/tables/`](../../outputs/tables/)
- **Complete Research Manuscript:** Stored in [`paper/manuscript/`](../../paper/manuscript/)
