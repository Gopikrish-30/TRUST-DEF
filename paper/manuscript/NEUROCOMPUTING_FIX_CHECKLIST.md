# Surgical Fix Checklist — *Neurocomputing* v2 (Updated after Batches A–D)

All experimental, statistical, and figure-level fixes have been **completed and verified** on disk. Only final Overleaf assembly/upload of the user's original `cas-dc` preamble/text remains (no local `pdflatex` is installed on this Mac).

## P0 — Must-Fix Bugs

- [x] **Fresh Stage 3 figures generated** (`outputs/figures/fig0`–`fig6`, PDF + 300-DPI PNG) — replace old Stage 2 Figs. 2–7 in Overleaf!
- [x] **All new v2 + Batch A/B/C figures generated & visually verified** (`fig7`–`fig14`, PDF + 300-DPI PNG, zero legend/label overlap).
- [x] **Citations fixed in `references.bib`** — added `gorodkin2004comparing`, `chicco2020advantages`, `fips180_4`, `haber1991time`, `saerens2002adjusting`, `madry2018towards`, `goodfellow2015explaining`, `lakshminarayanan2017simple`, `lee2018simple`, plus all Option 2 references (deduplicated!).
- [x] **Actual paired DeLong & McNemar tests executed** (`outputs/metrics/final_controls_NF-ToN-IoT-v2.json`).
- [x] **Remove missing `--` cells from `tab:v2_unified`** (filled `LogReg`, `RF/bin`, `LGBM/bin`, `RF/multi`, `sqrt-LGBM`).
- [ ] **In Overleaf `main.tex`:**
  - Switch header string to `Preprint submitted to Neurocomputing`.
  - Fix page 7 `scipy.optimize.minimize_scalar` column wrap (`\allowbreak` or `\texttt{minimize\_\allowbreak scalar}`).
  - Reconcile Table 12 vs. Table 19 (`[D] Holdout AUROC`) and Sec. 6.5 prose (`0.9208` vs. `0.9248`) to match `final_results_manifest.json`.
  - Fix Appendix A Table 20 `log1p` markers (`+`) to match `configs/neurocomputing_v2.yaml` (`LONGEST_FLOW_PKT`, `SHORTEST_FLOW_PKT` — NOT `DURATION_IN`/`DURATION_OUT`).
  - **CRITICAL:** Retract the Stage 2→3 causal claim that "eliminating shared host pairs raises OOD AUROC" — replace with our verified Matched-Control finding (`fig12`: `0.9758` overlap vs. `0.9564` zero-overlap RF).
  - Sync GitHub `master` URL in `Data and code availability` after pushing.

## P1 — All Reviewer-Defense Weaknesses Addressed (Batches A–C)

- [x] **LightGBM multiclass collapse fixed:** `sqrt` weighting (`0.9861 ± 0.0002` MCC, `0.7003 ± 0.0385` Macro-F1).
- [x] **Matched-size / class-ratio overlap control** (`batch_a_fixes_NF-ToN-IoT-v2.json`, `fig12`).
- [x] **LOFO zero-overlap audit (`dos+inj`, `ddos`, `password`, `scanning`)** (`batch_b_lofo_NF-ToN-IoT-v2.json`, `fig11` — exposes `99.4%` benign absorption on `scanning`!).
- [x] **`Flow-RAG` tested on best Tier-1 models (`RF`, `sqrt-LGBM`) at 200k bank / 100k queries** (`batch_a_fixes_NF-ToN-IoT-v2.json`, `fig14a`).
- [x] **3-seed neural replication + 3-member Deep Ensemble (epistemic MI)** (`batch_c_multiseed_neural_NF-ToN-IoT-v2.json`, `fig14b`).
- [x] **Reverse cross-dataset transfer (`UNSW → ToN`) + Saerens EM prior-shift diagnostic** (`batch_a_fixes_NF-ToN-IoT-v2.json`).
- [x] **Constrained FGSM / PGD-5 evasion + 3-model telemetry corruption** (`batch_a_fixes_NF-ToN-IoT-v2.json`, `fig13`).
- [x] **`LogReg` Isotonic calibration fix (`29.8% → 1.90%` bin, `26.4% → 8.62%` multi)** (`batch_a_fixes_NF-ToN-IoT-v2.json`).
- [x] **Binary Randomized APS (`avg_set_size 1.72–2.00 → 1.03–1.08`)** (`batch_a_fixes_NF-ToN-IoT-v2.json`).
- [x] **Buffered `EvidenceLog.append_batch()` (`2,260.1 → 13.2 µs/record`, 171.4× speedup)** (`src/trust_def/evidence_log.py`).

## Explicitly Disclosed Scope Boundaries (Cannot Be Fixed on NetFlow v2)

- **No temporal split:** `NF-ToN-IoT-v2` and `NF-UNSW-NB15-v2` omit flow timestamps.
- **Rare-class test scarcity under strict Approach A:** `0 ransomware`, `2 backdoor`, `6 xss`, `65 mitm`.
- **Packet-level / PCAP adversarial validity:** bounded to standardized train-clipped tabular FGSM/PGD-5.
- **Third dataset (`NF-CSE-CIC-IDS2018-v2`):** omitted due to workstation size limits; explicitly listed for future work.
