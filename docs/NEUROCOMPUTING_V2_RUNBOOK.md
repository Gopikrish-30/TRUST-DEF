# TRUST-DEF Neurocomputing v2 — Status & Runbook

All new code on branch `neurocomputing-v2` is **100% additive** and reuses the
frozen **Stage 3 Approach A** split (`0/256` holdout host-pair overlap) with
**zero retraining** of LogReg, Random Forest, or LightGBM.

## Current Status (Verified on Apple M4, 16 GB RAM, PyTorch MPS)

- **Datasets verified (BagIt SHA-1):**
  - `NF-ToN-IoT-v2.csv`: `c0e014512c9a825146c52982d3cf12d3fce1ccc9` (16,940,496 flows)
  - `NF-UNSW-NB15-v2.csv`: `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0` (2,390,275 flows)
- **Exact Approach A split rebuilt & verified:** `data/manifests/splits_NF-ToN-IoT-v2.npz`
  (`ce6e95434cfaf51f6a0ce3bf73848def527cb17a3808851bff46c879d3dd8bf1`) — matches
  Stage 3 PDF Table 4 & Table 6 **row-for-row** (`6,635,735` train · `480,567` cal ·
  `1,669,076` val · `1,214,730` test · `1,397,074` holdout · `5,543,314` excluded).
- **Tests:** **47/47 passing** (`pytest`).
- **Cached text embeddings:** `data/processed/bge_small_attack_embeddings.npz`
  (`BAAI/bge-small-en-v1.5`, 3 templates × 10 ToN + 10 UNSW classes, SHA `abdbdb14d7dc8ad8`).
- **Option 2 `seed 42` suite COMPLETE** (`1,000,000` rare-preserving train rows;
  **100% full** `cal`/`val`/`test`/`unknown_holdout`/`UNSW` evaluation) — saved in
  `outputs/metrics/option2_results_NF-ToN-IoT-v2.json`.

### Verified Option 2 Results Summary (`seed 42`)

| Model | Task | MCC | Macro-F1 | Raw → Best ECE | Err AUROC (Ent / 1-MSP) | Holdout OOD (Ent / En / Vac or Cos) | CRC Cov @ Risk |
|---|---|---:|---:|---|---:|---|---|
| `ft_transformer` | Binary | `0.9352` | `0.9675` | `0.46%` (uncal) | `0.9474` / `0.9475` | `0.8592` / `0.8274` / — | `90.4%` @ `0.715%` |
| `evidential_ftt` | Binary | `0.9284` | `0.9638` | `5.23%` → `1.86%` (Beta) | `0.9284` / `0.9282` | `0.7297` / `0.7297` / `0.7297` | `88.1%` @ `0.770%` |
| `ft_transformer` | Multi | `0.8959` | `0.4168` | `2.05%` → `1.52%` (Dir.) | `0.9348` / `0.9366` | `0.8758` / `0.8946` / — | `78.9%` @ `0.615%` |
| `evidential_ftt` | Multi | `0.7625` | `0.3110` | `30.13%` → `3.35%` (Dir.) | `0.9508` / `0.9677` | `0.7681` / `0.7801` / `0.7801` | `68.9%` @ `0.038%` |
| `flow_text_clip` | Multi | `0.8900` | `0.4119` | `1.97%` → `1.54%` (Temp) | `0.9293` / `0.9267` | `0.8398` / `0.8654` / `0.8642` (Cos) | `83.2%` @ `1.295%` |
| `learned_proto_control` | Multi | `0.8496` | `0.3858` | `3.65%` → `2.55%` (Temp) | `0.9298` / `0.9347` | `0.8151` / `0.8113` / `0.8095` (Cos) | `75.9%` @ `0.866%` |

- **`MahalanobisOOD` (`train` 200k subsample):** `0.8322` AUROC on held-out `dos`/`injection`, **`0.9506` AUROC (`0.9714` AUPRC)** on `NF-UNSW-NB15-v2` shift (`52.44%` flagged at `0.60%` test FPR).
- **`DriftAwareGate` (`MSP + Mahalanobis`) on UNSW:** lifts deferral from `5.15% → 86.17%` (`ft_transformer`, rescuing `18.46%` high-confidence errors) and `7.64% → 73.91%` (`evidential_ftt`, rescuing `33.64%`).
- **`Flow–Text CLIP` vs. `learned_proto_control`:** frozen `bge-small` text semantics improved MCC (`+0.0404`), Macro-F1 (`+0.0261`), ECE (`-1.01 pp`), AURC (`-36%`), Cosine OOD (`+0.0547`), and Energy OOD (`+0.0541`); paraphrasing ablation revealed high sensitivity (`technical_netflow`: `0.8642`, `behavioral_minimal`: `0.7175`, `concise_mitre`: `0.2567`) and weak zero-shot UNSW naming (`Macro-F1 = 0.0839`).

## Pending Step (When Old Laptop Is Recovered)

1. Copy/push the frozen **Stage 3 classical** artifacts (**no retraining**):
   - `outputs/predictions/pred_NF-ToN-IoT-v2_*_seed{42,13,2024}_*.npz`
   - `outputs/metrics/train_manifest_NF-ToN-IoT-v2.json` and `final_results_manifest.json`
   - `experiments/logs/stage3_training.log` + `stage2_archive_manifest.json`
2. Run zero-retraining post-hoc upgrades on the 18 classical runs:
   ```bash
   python scripts/run_neurocomputing_suite.py --config configs/neurocomputing_v2.yaml --mode posthoc
   ```
3. Regenerate Figs. 2–7 directly from Stage 3 + v2 JSONs and apply `paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md`.
4. *(Optional)* Run `scripts/run_option2_m4.py --seeds 13 2024` or `--train-cap 0` on a Colab/Kaggle T4 GPU for full 3-seed / 6.64M-row neural parity.

## Re-Running From Scratch

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements.txt
pip install torch transformers
PYTHONPATH=src python scripts/verify_approach_a_split.py
PYTHONPATH=src python scripts/run_option2_m4.py --seeds 42 --train-cap 1000000 --epochs 6
```
