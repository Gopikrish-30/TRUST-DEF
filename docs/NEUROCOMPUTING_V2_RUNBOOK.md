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

## Pending Step (Optional / Final Submission)

1. *(Optional, if old laptop returns)* Copy frozen Stage 3 classical `.npz` files to run full 3-seed `calext` + `conformal` on `LogReg` too. (Note: `RF` bin/multi, `LightGBM` bin, and 3-seed `LightGBM` `none`/`sqrt` weight ablations are **already completed** locally in `outputs/metrics/final_controls_NF-ToN-IoT-v2.json`!)
2. **All new figures (`fig7`–`fig10`) and ready-to-insert LaTeX (`paper/manuscript/neurocomputing_v2_sections.tex`) are ready** — integrate with fresh Stage 3 `fig0`–`fig6`, fix remaining items in `paper/manuscript/NEUROCOMPUTING_FIX_CHECKLIST.md`, compile, and submit!
3. *(Optional)* Run `scripts/run_option2_m4.py --seeds 13 2024` or `--train-cap 0` on a Colab/Kaggle T4 GPU for full 3-seed / 6.64M-row neural parity.

## Additional Verified Experiments (Completed on M4)

- **`outputs/metrics/final_controls_NF-ToN-IoT-v2.json`:**
  - LightGBM multiclass `sqrt` weighting fixes Stage 3 collapse: `MCC 0.4784±0.3611 → 0.9861±0.0002`, `Macro-F1 0.330 → 0.700`, `ErrAUROC 0.9728`, `OOD 0.9453`, `CRC 92.7%–95.0% @ 0.10%–0.16%`.
  - Isotonic wins on trees (`0.23%–0.35%` ECE); Beta wins on `evidential/binary` (`1.86%`); Dirichlet wins on neural multiclass (`1.52%`, `3.35%`).
  - `DriftAwareGate` on UNSW: `RF 2.24% → 82.52%`, `LightGBM 0.03% → 52.77%` (`50.78%` rescued!).
  - DeLong & McNemar: `RF` vs. `LGBM` binary equal accuracy (`p=0.959`), `RF` better OOD (`Δ=+0.0036, p=3.0e-219`).
- **`outputs/metrics/flow_rag_soc_NF-ToN-IoT-v2.json` & `sample_triage_cards_NF-ToN-IoT-v2.json`:**
  - `Flow-RAG` k-NN (`50k` rare-preserving train bank, `k=15`, `42.2 µs/deferred flow`): **`0.8815`** holdout AUROC, **`0.9794`** UNSW AUROC (`63.7%` recall @ `0.36%` test FPR).
  - Deferred accuracy jump: `FT-T` **`74.4% → 85.4%` (`+11.0 pp`, MCC `0.8985 → 0.9316`)**; `Flow–Text CLIP` **`76.9% → 87.6%` (`+10.6 pp`, MCC `0.8929 → 0.9364`)**.
  - Tier-1/Tier-3 disagreement enrichment: **`46.2×`** / **`45.1×`** higher error rate!
  - Faithfulness: **`2,000/2,000 (100.0%)`** verified; SHA-256 `EvidenceLog` verified (`chain_ok=true`, `0.024s`).

## Re-Running From Scratch

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements.txt
pip install torch transformers
PYTHONPATH=src python scripts/verify_approach_a_split.py
PYTHONPATH=src python scripts/run_option2_m4.py --seeds 42 --train-cap 1000000 --epochs 6
```
