# Surgical Fix Checklist for the Submitted Manuscript (*Neurocomputing* v2)

This checklist tracks every concrete defect identified in the rejected 21-page
`cas-dc` PDF (`Preprint submitted to Computers & Security`) alongside the new
Option 2 upgrades prepared on branch `neurocomputing-v2`.

## P0 — Must-Fix Bugs (Before Any Resubmission)

- [ ] **Replace all 6 stale Stage 2 figures (Figs. 2–7)** — currently contradicting adjacent Stage 3 tables:
  - `Fig. 2` (p. 10): shows `ransomware` = `1.00` predicted Benign & `xss` = `0.98` recall, vs. Table 6 (`ransomware` support `0`, `xss` = `0.333`).
  - `Fig. 3` (p. 11): shows `0.83%→0.49% (T=0.81)`, `1.57%→0.91% (T=0.86)`, `25.78%→17.81% (T=6.43)`, vs. Table 7.
  - `Fig. 4` (p. 12): shows `0.995, 0.977, 0.879, 0.961, 0.492, 0.781`, vs. Table 8 (`0.9801, 0.9746, 0.2062, ...`).
  - `Fig. 5` (p. 13): shows `AURC=0.000570/0.000606` & `0.000027`, vs. Table 10 (`0.000279/0.000292` & `0.000178`).
  - `Fig. 6` (p. 14): shows `0.921/0.18, 0.819/0.14, 0.790/0.12, ...`, vs. Table 12 (`0.9611/47.35%, 0.9349, ...`).
  - `Fig. 7` (p. 15): shows `14.2×, 6.5×, 0.66×`, vs. Table 15 (`12.73×, 4.90×, 0.22×`).
- [ ] **Sync GitHub repo with Stage 3 + v2** so the `Data and code availability` URL matches every table, manifest, and test count claimed in the text.
- [ ] **Reconcile Table 12 vs. Table 19 (`[D] Holdout AUROC`)**: every row disagreed (`0.2224` vs. `0.210`, `0.9349` vs. `0.936`, `0.9265` vs. `0.930`, `0.6154` vs. `0.628`, `0.9611` vs. `0.962`, `0.6458` vs. `0.647`).
- [ ] **Reconcile Sec. 6.5 prose (`0.9208`) vs. Table 13 (`0.9248`)** for Stage 2 multiclass RF OOD AUROC (and `0.8178/0.7807/0.3556` vs. repo JSONs `0.8194/0.7903/0.3470`).
- [ ] **Fix wrong citations**:
  - Page 8, Sec. 4.7 Eq. (9) MCC: remove `[40, 41]` (DeLong & McNemar) and cite Gorodkin (2004) / Chicco & Jurman (2020) — then actually *run* `paired_delong_test()` and `paired_mcnemar_test()` from `conformal.py` in the Results section!
  - Page 9 (top): remove `[36]` (Scikit-learn!) from SHA-256 hash chaining; cite FIPS 180-4 / Haber & Stornetta (1991).
- [ ] **Fix column overflow on page 7** (`scipy.optimize.minimize_scalar` colliding into col. 2 as `minimizacross`).
- [ ] **Fix Appendix A Table 20 `log1p` markers (`+`)**: verify against exact Stage 3 config (`LONGEST_FLOW_PKT`, `SHORTEST_FLOW_PKT` vs. `DURATION_IN`, `DURATION_OUT`).

## P1 — Content & *Neurocomputing* Framing Upgrades

- [ ] Switch venue string (`Preprint submitted to Neurocomputing`) and check `cas-dc` / `elsarticle` guidelines.
- [ ] Reframe internal engineering terms: `Stage 2` → *Standard Grouped Split (GS)*; `Stage 3 Approach A` → *Strict Disjoint-Pair Split (DPS)*.
- [ ] Consolidate **22 tables → 10–12 crisp main-body tables** (move raw 18-run ledger and full 37-feature list to Supplementary/Appendix).
- [ ] Integrate **new results from `neurocomputing-v2`**:
  - Extended calibration (`calibration_ext.py`: Temperature vs. Isotonic vs. Beta vs. Dirichlet; using true neural logits where available).
  - Conformal Risk Control & LAC/Mondrian/APS sets (`conformal.py`).
  - Non-probability OOD + `DriftAwareGate` (`ood_baselines.py`: Mahalanobis, Energy, Isolation Forest fixing UNSW's `4.05%` quantile saturation).
  - Option 2 neural suite (`train_neural.py`: `FT-Transformer`, `Evidential Dirichlet` vacuity, `Deep Ensemble` mutual information).
  - Contrastive `Flow–Text` zero-shot dual encoder (`flow_text_clip.py` + `LearnedPrototypeControl` + 3-template paraphrase sensitivity + zero-shot `dos`/`injection` naming solving benign absorption!).
  - Actual `paired_delong_test()` & `paired_mcnemar_test()` p-values!
- [ ] Update **Table 1** to accurately compare neural uncertainty, conformal risk control, and zero-shot Flow–Text baselines.
