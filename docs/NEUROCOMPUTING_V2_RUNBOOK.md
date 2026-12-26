# TRUST-DEF Neurocomputing v2 — Plug-and-Run Playbook

All new code on branch `neurocomputing-v2` is **100% additive** and reuses your
frozen **Stage 3 Approach A** splits and 18 saved classical predictions
(**zero retraining** of LogReg, Random Forest, or LightGBM).

## 1. When Your Old Laptop Is Recovered (Next Week)

Copy/push the frozen Stage 3 artifacts into this repository (do **not** overwrite
the new `neurocomputing-v2` modules):

- `data/manifests/splits_NF-ToN-IoT-v2.npz` and `.json` (Approach A, `0/256` overlap)
- `data/processed/preprocessor_NF-ToN-IoT-v2.joblib`
- `outputs/predictions/pred_NF-ToN-IoT-v2_*_seed{42,13,2024}_*.npz`
- `outputs/metrics/train_manifest_NF-ToN-IoT-v2.json` and `final_results_manifest.json`
- `data/raw/NF-ToN-IoT-v2.csv` and `data/raw/NF-UNSW-NB15-v2.csv` (for Option 2 training & UNSW eval)
- Stage 3 `experiments/logs/stage3_training.log` + `stage2_archive_manifest.json`

## 2. Environment Setup (Python 3.11+ Recommended)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
# For Option 2 neural models (CUDA / Apple M4 MPS / CPU):
pip install torch transformers
```

## 3. Run Post-Hoc Upgrades (CPU, Seconds–Minutes, ZERO Retraining)

Runs extended calibration (**Temperature, Isotonic, Beta, Dirichlet**), **tie-aware
gating (Algorithm 2)**, **Conformal Risk Control (CRC)**, and **LAC / Mondrian / APS
conformal sets** directly on your saved Stage 3 `.npz` files:

```bash
python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode posthoc
```

Outputs:
- `outputs/metrics/calibration_ext_NF-ToN-IoT-v2.json`
- `outputs/metrics/conformal_and_gating_NF-ToN-IoT-v2.json`

## 4. Run Option 2 Neural Models (Colab T4 or Apple M4 MPS)

Trains **ONLY** the new neural models on the exact frozen Stage 3 splits:
- `ft_transformer` (binary + 8-class, seeds `42, 13, 2024`, true pre-softmax logits)
- `evidential_ftt` (Dirichlet head with epistemic vacuity `u`)
- Deep Ensemble decomposition (`ensemble_*_test.npz`: aleatoric vs. epistemic MI)
- `flow_text_clip` (Contrastive Flow–Text dual encoder + 3-template paraphrase sensitivity)
- `learned_proto_control` (no-text prototype ablation control)

```bash
python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode neural
```

## 5. Regenerate All Figures & Apply Paper Fixes

1. Regenerate Figs. 2–7 strictly from Stage 3 + v2 JSONs (replacing the 6 stale Stage 2 plots).
2. Apply every checklist item in `paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md`.
3. Push the unified Stage 3 + `neurocomputing-v2` repo to GitHub before resubmitting.
