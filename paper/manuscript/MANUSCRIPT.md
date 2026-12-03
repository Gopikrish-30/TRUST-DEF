# TRUST-DEF: Leakage-Aware Trustworthiness Evaluation for NetFlow Network Intrusion Detection

**TRUST-DEF Authors**  
*Working Manuscript Draft (Target: Elsevier Computers & Security)*

---

## Abstract
Machine learning-based Network Intrusion Detection Systems (NIDS) routinely report benchmark accuracies exceeding 99%, yet operational reliability requires knowing when predictions cannot be trusted. We present a full-scale, leakage-aware trustworthiness evaluation (**TRUST-DEF**) across all **16,940,496 flows** of `NF-ToN-IoT-v2` and **2,390,275 flows** of `NF-UNSW-NB15-v2` on an identical 43-feature NetFlow v2 schema after removing IP, port, and TTL shortcuts and grouping splits by host pair. Across `3,199,345` untouched test flows (`seed 42`, with 500-replicate host-pair cluster bootstrap 95% CIs), our empirical findings reveal both strengths and sharp limitations:
1. **Calibration:** Binary Random Forest (`0.83%` ECE) and LightGBM (`0.69%` ECE) are already well-calibrated before scaling, so temperature scaling provides modest reductions (`0.49%`, `0.50%`), while balanced class weighting (`class_weight="balanced"`) destabilizes multiclass LightGBM (`25.97%` error, `T=6.43`).
2. **Error Detection:** Predictive uncertainty strongly separates mistakes from correct predictions on `3.20M` test flows—binary Random Forest achieves **0.9948** AUROC (capturing **90.8%** of all errors in the top 1% and **98.3%** in the top 5% most uncertain flows), and multiclass Random Forest achieves **0.9707** AUROC via `1-MSP` (**81.1%** in the top 5%).
3. **Held-Out Families:** Across `1,397,074` held-out `dos` (`712,609`) and `injection` (`684,465`) flows (`256` host pairs), multiclass Random Forest ranks held-out traffic at **0.9208** entropy AUROC (three-stratum exact-AUROC bootstrap 95% CI **`[0.8736, 0.9727]`**; `0.9261` via `1-MSP`, CI `[0.8834, 0.9732]`), driven primarily by `injection` (`44.5%` recall at the 5% validation FPR threshold; `75.5%` at oracle 5% test FPR), whereas `dos` overlaps with known classes (`10.1%` missed as `Benign`). Although `94` held-out pairs (`1,352,794` flows, `96.83%`) share IPs with known splits because held-out classes are separated before group splitting, a strictly disjoint sensitivity analysis on the remaining `162` pairs (`44,280` flows, `3.17%`) gives **`0.9469`** `[0.9030, 0.9839]` entropy AUROC for multiclass RF (though disjoint recall CI spans `[0.0061, 0.6698]`) and **`0.9891`** `[0.9808, 0.9963]` for binary RF; given its `3.17%` flow share and wide recall bounds, this provides supporting sensitivity evidence rather than standalone proof against host-pair dependence.
4. **Selective Deferral (`ACCEPT` vs. `DEFER`):** Using raw `MSP`, multiclass Random Forest achieves `AURC = 0.000570` with a retrospective `1%`-risk bound of **`98.66%`** on the test curve and lowers accepted error from `1.49%` to **0.0092%** at 80% coverage; calibrating a tie-safe empirical `≤1%` validation operating point under `MSP >= τ_val` (`τ_val = 0.825042`, `0.993%` val risk; not a formal distribution-free risk guarantee) and applying it untouched to test automates **`95.20%`** of traffic at **`0.3073%`** risk (`99.56%` at `0.1757%` for binary RF; `99.89%` at `0.2888%` for binary LightGBM at `0.601670`), whereas `logreg/binary`, `logreg/multiclass`, and `lightgbm/multiclass` conservatively abstain completely (`τ_val = 1.01`, `0.00%` coverage). Meanwhile, `weighted_trust_score` fixes `drift=0` (with `drift.py` implemented standalone) and does not beat raw `MSP`.
5. **Cross-Network Shift:** Zero-shot transfer from `NF-ToN-IoT-v2` to `NF-UNSW-NB15-v2` collapses discrimination (`MCC ≈ 0`), while Random Forest mean predictive entropy surges **14.22×** (`0.0408 -> 0.5799`), triggering deferral on **78.1%** of foreign flows (`6.52×` and `27.2%` deferral for LightGBM with `0.744` UNSW error-detection AUROC).

Offline Windows CPU batch-inference throughput (including preprocessing, temperature scaling, and entropy scoring on a 50k-flow batch, excluding live packet capture) is **106k–143k flows/s** for Random Forest (`7.0–9.4 µs/flow`) and **61.7k flows/s** for binary LightGBM (`16.2 µs/flow`). A tamper-evident SHA-256 hash-chained `evidence_log` module is implemented and unit-tested as a standalone prototype not dispatched by the CLI runner.

---

## Summary Tables & Findings

- Full verified metrics and bootstrap 95% confidence intervals are stored in `outputs/metrics/posthoc_windows_audit.json`.
- All figures (`outputs/figures/fig1`–`fig6`) and LaTeX tables (`outputs/tables/table1`–`table3`, `table5`–`table7`) are generated directly from verified Windows full-scale JSONs via `scripts/generate_publication_artifacts.py`.
- Detailed provenance and archived dev-run separation are documented in `RUN_PROVENANCE.md`.
