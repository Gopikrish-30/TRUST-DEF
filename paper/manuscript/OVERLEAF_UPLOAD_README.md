# Overleaf Upload & Assembly Guide (*Neurocomputing* `cas-dc`)

No local LaTeX binary (`pdflatex`/`xelatex`/`tectonic`) is installed on this Mac, so final PDF compilation happens directly on Overleaf.

## Files to Upload to Overleaf

1. **Replace `figs/` contents** with all 15 fresh PDF/PNG figures from `outputs/figures/`:
   - `fig0_architecture_pipeline.pdf` – `fig6_confusion_matrix.pdf` (fresh Stage 3 — replaces stale Stage 2 Figs. 2–7!)
   - `fig7_classical_vs_neural_vs_sqrt.pdf` (unified classical vs. neural vs. `sqrt`-LGBM)
   - `fig8_drift_aware_unsw.pdf` (`DriftAwareGate` on UNSW)
   - `fig9_flow_text_clip_ablation.pdf` (`Flow-Text CLIP` vs. control + prompt sensitivity)
   - `fig10_flow_rag_soc_cascade.pdf` (`Flow-RAG` 50k bank + neural rescue)
   - `fig11_lofo_generalization.pdf` (LOFO 4-family OOD & `99.4%` `scanning` absorption)
   - `fig12_matched_control_vs_approach_a.pdf` (matched-size overlap control caveat)
   - `fig13_adversarial_pgd_vs_maha.pdf` (constrained FGSM/PGD-5 vs. Mahalanobis + corruption)
   - `fig14_rag_override_and_ensemble.pdf` (`Flow-RAG` auto-override rule + 3-seed neural ensemble)
2. **Replace `references.bib`** with `paper/manuscript/references.bib` (35 verified, deduplicated entries).
3. **Include new sections** by uploading `paper/manuscript/neurocomputing_v2_sections.tex` and adding `\input{neurocomputing_v2_sections}` right before your Discussion / Limitations section (remove any duplicate text that conflicts with old Stage 2→3 claims).

## Mandatory 5-Minute Text Edits in Your Overleaf `main.tex`

1. Change footer `Preprint submitted to Computers & Security` → `Preprint submitted to Neurocomputing`.
2. **Retract old Stage 2→3 causal claim** in Abstract/Contributions/Results: *do NOT claim* "removing shared host pairs raises OOD AUROC" — cite `fig12` (`0.9758` overlap control vs. `0.9564` zero-overlap RF; `0.9439` vs. `0.9428` `sqrt`-LGBM).
3. Update `Data and code availability` URL to the synced `master` commit.
4. Fix MCC citation (`\citep{gorodkin2004comparing,chicco2020advantages}`), SHA-256 citation (`\citep{fips180_4,haber1991time}`), page 7 `minimize\_\allowbreak scalar` wrap, Table 12 vs. Table 19 mismatch, Sec. 6.5 `0.9208→0.9248`, and Appendix A `log1p` markers (`LONGEST_FLOW_PKT`, `SHORTEST_FLOW_PKT`).
5. Add the 4 explicitly disclosed scope boundaries (no timestamps, rare-class scarcity, tabular FGSM/PGD scope, standardized-space scaling caveat).

## Verify Before Submitting

- Zero `??` undefined citations or references in Overleaf log.
- Zero overfull `\hbox` warnings on equations/tables.
- Every number in Abstract/Highlights matches Tables 1–10 and `outputs/metrics/*.json`.
