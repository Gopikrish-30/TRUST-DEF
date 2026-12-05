# TRUST-DEF — End-to-End Research Documentation

**Trustworthiness-Aware Intrusion Detection under Distribution Shift and Unseen Attacks**

Status: Stage 3 complete — strictly overlap-free splits (`0` held-out overlap), `3`-seed (`[42, 13, 2024]`) full-scale `16.94M`-row execution (`18` runs), and `2.39M` cross-dataset transfer verified; see `docs/FINAL_RESEARCH_AUDIT.md` and `docs/training_and_results_report.md`.
Last updated: 2026-12-05.

This document is the single authoritative description of the project: what it is,
the problem it solves, how it differs from prior work, the novelty claim, the
dataset, the architecture, the end-to-end process, and exact run instructions.

Supporting documents:
- [`data_dictionary.md`](data_dictionary.md) — every feature, label, and the leakage policy
- [`threat_model.md`](threat_model.md) — in-scope / out-of-scope assumptions
- [`experiment_protocol.md`](experiment_protocol.md) — per-experiment protocol and metrics

---

## 1. What this is

TRUST-DEF is a reproducible research framework that extends a machine-learning
network intrusion-detection system (IDS) so it does not merely classify traffic,
but also estimates **when its own prediction is unreliable** and acts on that
estimate by abstaining or escalating to a human analyst.

A conventional IDS maps a flow record `x` to a predicted class and probability
`f(x) -> (y_hat, p_hat)`. TRUST-DEF adds four signals around that core:

1. **Calibrated confidence** — does `p_hat` actually reflect empirical accuracy?
2. **Predictive uncertainty** — entropy / margin / max-softmax of the output.
3. **Distribution-shift indicators** — is live traffic statistically different
   from the training reference?
4. **Unknown-attack (open-set) scoring** — is this flow from an attack family the
   model was never trained on?

These feed a **two-way selective decision policy**: `ACCEPT` (high-trust
predictions) or `DEFER` (uncertain / shifted predictions routed for fallback or
analyst triage). A tamper-evident SHA-256 hash-chained `evidence_log` module is
implemented and unit-tested as a standalone prototype, though it is not yet
dispatched by the main CLI experiment runner.

It is a **defensive, offline research study** on public benchmark data. It does
not connect to, scan, or act on any live network.

---

## 2. The research work and the problem it solves

### 2.1 Problem

A high predicted probability is **not** evidence that a prediction is correct.
IDS reliability degrades under distribution shift, unseen attack categories,
corrupted/manipulated features, and poor calibration. A conventional random
train/test split hides these failures and produces over-optimistic results.

In a mission-critical setting an untrustworthy prediction causes either a missed
attack or a disruptive false alarm. A useful system must separate **"this is an
attack" confidence** from **"I am operating in a familiar, well-supported regime"**
confidence — and be allowed to abstain.

### 2.2 Research question

> Can an ML-based IDS estimate and communicate the reliability of its predictions
> under distribution shift, unknown attack categories, and controlled input
> manipulation — and use that estimate to support safer selective decisions?

### 2.3 Hypotheses (to be tested, not assumed)

- **H1** Post-hoc probability calibration (temperature scaling) lowers
  calibration error (`ECE`/`NLL`) on an untouched set when raw probabilities
  are miscalibrated.
- **H2** Predictive uncertainty separates in-distribution classification errors
  from correct predictions under shortcut-removed, host-pair-isolated known
  evaluation.
- **H3** Held-out attack families and cross-dataset distribution shift trigger
  elevated predictive uncertainty relative to known in-distribution test flows.
- **H4** A two-way selective deferral policy (`ACCEPT` vs. `DEFER`) lowers
  accepted error relative to full automation, and is compared against a
  weighted composite score (`decision_policy.py`, currently with `drift=0`).

Supporting (non-`H1–H4`) analyses quantify feature-corruption sensitivity and
offline batch-inference efficiency (50k-flow latency, throughput, and loaded
process RSS), evaluated on the full-scale Windows `seed 42` run with
500-replicate host-pair cluster bootstrap 95% CIs rather than multi-seed
averages.

### 2.4 The honesty discipline (built into the code)

- No metric is ever hand-entered. Every number is produced by a module from
  stored predictions (`outputs/`).
- Preprocessing is fit on **train only**; calibration/threshold tuning use a
  **dedicated partition**, never test labels.
- A **decision gate**: if calibration + uncertainty + drift + selective prediction
  do not beat simpler baselines, we report that and revise the question rather
  than adding modules to look novel.

---

## 3. How this differs from existing work, and the novelty claim

### 3.1 What already exists (and is NOT claimed as new)

Calibration (temperature scaling, isotonic), uncertainty estimation (entropy,
ensembles), drift/OOD detection (PSI, JS, OOD scoring), open-set/unknown-attack
recognition, and selective prediction (risk–coverage) **each individually exist**
for IDS and tabular ML. We do not claim to invent any of them.

### 3.2 The gap we test

The contribution is the **joint, leakage-aware evaluation of all four signals under
one controlled protocol**, measuring whether they improve *decision reliability*
beyond classification accuracy — on a feature schema that makes cross-dataset
transfer scientifically valid.

Narrow, defensible claim (to be confirmed by the Phase-1 literature audit):

> A reproducible trustworthiness-aware evaluation and decision framework that
> combines calibrated predictive uncertainty, distribution-shift indicators, and
> unknown-attack evaluation, and quantifies the effect of selective prediction on
> IDS error and coverage, using a standardized NetFlow feature set that supports
> valid cross-dataset generalisation testing.

### 3.3 Distinguishing design choices

| Dimension | Typical IDS paper | TRUST-DEF |
|---|---|---|
| Split | random | grouped (host-pair) leakage-aware; unknown-attack holdout |
| Target metric | accuracy / F1 | calibration, error-detection AUROC, risk–coverage, unknown-attack AUROC |
| Calibration data | often test | dedicated calibration partition |
| Cross-dataset | ad-hoc column mapping | identical 43-feature NetFlow v2 schema |
| Leakage control | rarely explicit | identifiers + TTL dropped, documented, unit-tested |
| Decision output | class | ACCEPT / DEFER (2-way gate; prototype forensic log in `evidence_log.py`) |

### 3.4 Difference from the authors' prior work

Prior explainable-IDS work (SHAP/LIME, interaction graphs, counterfactuals) is
**not** reused as the contribution. The primary contribution here is **prediction
reliability under shift / unseen attacks**, with tamper-evident records as
secondary support — not another RF+SHAP+graph system.

---

## 4. Dataset

### 4.1 Primary: NF-ToN-IoT-v2

Standardized NetFlow v2 dataset (Sarhan, Layeghy & Portmann, 2022), derived from
the ToN-IoT testbed PCAPs via nProbe (NetFlow v9), 43 flow features.

| Property | Value |
|---|---|
| Flows | 16,940,496 (verified) |
| Benign / attack | 6,099,469 / 10,841,027 |
| Classes | 10 (`Benign`, backdoor, ddos, dos, injection, mitm, password, ransomware, scanning, xss) |
| Features | 43 NetFlow + `Label` (binary) + `Attack` (family) |
| CSV size | 2.68 GB |
| Source | https://staff.itee.uq.edu.au/marius/NIDS_datasets/ (NetFlow V2 tab) |
| Licence | academic research use; cite Sarhan et al. 2022 |

**Provenance / integrity (verified in this project):**
- Shipped as a UQ BagIt bag (creator: Mohanad Sarhan, handle 102.100.100/388313).
- SHA-1 `c0e014512c9a825146c52982d3cf12d3fce1ccc9` matches the official manifest.
- Audit confirmed: 0 duplicate rows, 0 missing, 0 infinite; all 10 class counts
  match the official distribution exactly.
- Stored at `data/raw/NF-ToN-IoT-v2.csv`; BagIt metadata preserved in
  `data/raw/NF-ToN-IoT-v2_provenance/`.

### 4.2 Why this dataset family (vs original TON_IoT / CIC / UNSW)

The NF-*-v2 family (NF-ToN-IoT-v2, NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2) shares
an **identical 43-feature schema**. This makes cross-dataset evaluation valid with
no hand-waved feature mapping — the single biggest acceptance risk of the project
is addressed at the data layer. The NetFlow CSVs are also a few GB each, not the
450 GB raw-PCAP originals.

### 4.3 Secondary (download later, same schema, for Phase 9)

| Dataset | Flows | Role |
|---|---|---|
| NF-UNSW-NB15-v2 | 2,390,275 | cross-dataset transfer |
| NF-CSE-CIC-IDS2018-v2 | 18,893,708 | external benchmark |

### 4.4 Leakage policy (applied in exactly one place: the config)

From 43 features we drop:
- **Identifiers** (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`)
  — trivially encode attacker/victim node identity.
- **TTL leakage features** (`MIN_TTL`, `MAX_TTL`) — reported extremely correlated
  with the label by Sarhan et al.; confirmed in our audit.

Result: **37 model features**. The `IPV4_*` columns are retained outside the model
as the **grouping key** for leakage-aware splitting. See `data_dictionary.md`.

---

## 5. Research architecture

```
          data/raw/NF-ToN-IoT-v2.csv  (16.9M flows, 43 feat + 2 labels)
                              |
                      [1] data_audit         provenance, schema, dup/missing/inf,
                              |               class balance, leakage correlation
                              v
                      [2] splitting          grouped (host-pair) train/cal/val/test
                              |               + UNKNOWN-ATTACK HOLDOUT (dos, injection
                              |               removed from all known partitions)
                              v
                      [3] preprocessing      fit on TRAIN only: median-impute,
                              |               log1p heavy-tails, StandardScaler;
                              |               saved transformer + feature schema
                              v
                      [4] train_baselines    LogReg / RandomForest / LightGBM,
                              |               binary + multiclass, seeds {13,42,2024};
                              |               save probability vectors per partition
                              v
     +------------------------+------------------------+----------------------+
     |            |              |              |              |              |
 [5] evaluate  [6] calibrate  [7] uncertainty [8] drift   [9] unknown    (artefacts)
 macro-F1,     temperature,   entropy/MSP/    PSI / JS    known-vs-        all read the
 MCC, AUROC,   ECE/Brier/NLL, margin;         covariate   unknown OOD      SAME stored
 AUPRC, CM     reliability    error-ranking   shift        AUROC/AUPRC,    predictions
               diagrams       AUROC/AUPRC     indicators   recall@FPR
     |            |              |              |              |
     +------------------------+------------------------+----------------------+
                              |
                    [10] decision_policy      trust score (weighted) vs two-stage;
                              |               risk–coverage curves; AURC; trust vs
                              |               raw-confidence baseline
                              v
                    [11] evidence_log         prototype append-only JSONL, SHA-256 hash chain
                              |               (unit-tested; not CLI-dispatched)
                              v
                     outputs/ metrics, predictions, figures, tables
                              |
                     notebooks/figures.ipynb  (renders from saved artefacts ONLY)
```

### 5.1 Module map (`src/trust_def/`)

| Module | Responsibility |
|---|---|
| `config_loader.py` | typed config; derives the 37 `model_features` (leakage policy) |
| `utils.py` | seeding, logging, library-version capture, JSON IO |
| `io.py` | SHA-256, float32 downcast, chunked CSV reads, Parquet/NPZ |
| `data_audit.py` | Phase 2 audit (streaming over 16.9M rows) |
| `splitting.py` | grouped/random/temporal splits + unknown holdout + manifests |
| `preprocessing.py` | fit-on-train pipeline; persisted transformer + schema |
| `datasets.py` | materialise partitions from saved split indices |
| `train_baselines.py` | train models, save probability vectors per partition |
| `evaluation.py` | detection metrics from stored predictions |
| `calibration.py` | temperature scaling, ECE/Brier/NLL, reliability bins |
| `uncertainty.py` | entropy/MSP/margin + error-ranking AUROC/AUPRC |
| `drift.py` | PSI + Jensen–Shannon covariate-shift indicators |
| `unknown_attack.py` | known-vs-unknown OOD separation metrics |
| `trust_score.py` | normalised components + weighted trust score |
| `decision_policy.py` | risk–coverage, AURC, trust vs confidence baseline |
| `evidence_log.py` | hash-chained forensic event records |
| `robustness.py` | Phase 8 controlled perturbation sensitivity |
| `cross_dataset.py` | Phase 9 transfer to another NF-v2 dataset (schema-guarded) |
| `ablation.py` | Phase 10 component ablation table from stored metrics |
| `efficiency.py` | Phase 10 latency/throughput/memory/overhead |
| `run.py` | CLI entry point dispatching every stage |

### 5.2 Trust score & decision policy

The primary decision policy is a **two-way selective gate** (`ACCEPT` vs. `DEFER`)
using calibrated confidence (`MSP` or predictive entropy) thresholded on the
validation partition. While `drift.py` implements standalone covariate monitoring
(PSI / KS / Wasserstein), `weighted_trust_score` in `decision_policy.py` fixes
the drift term to zero (`drift=0`) and sets `ood=1−MSP` during selective
benchmarking. Because the composite score performs equivalently or slightly worse
than raw `MSP`, we report this negative finding explicitly and default to the
simpler raw `MSP` gate.

---

## 6. End-to-end research process (phases)

| Phase | Work | Deliverable | Status |
|---|---|---|---|
| 1 | Literature & novelty audit | gap matrix, final RQs | **done (integrated in paper)** |
| 2 | Dataset audit | audit report, data dictionary | **done (verified on 16.9M flows)** |
| 3 | Splits + preprocessing | split manifests, fitted transformer | **done (verified 5-way grouped split)** |
| 4 | Baselines | baseline metrics table | **done (all 6 models trained & evaluated)** |
| 5 | Calibration & uncertainty | ECE/Brier/NLL, error-detection | **done (binary <0.85% pre-cal; multiclass RF 1.57%->0.91%; 0.995 error AUROC)** |
| 6 | Drift & unknown-attack | shift + open-set results | **done (1.40M held-out attack AUROC 0.921)** |
| 7 | Trust score & selective policy | risk–coverage analysis | **done (98.66% automation at 1% risk via MSP)** |
| 8 | Robustness (controlled perturbations) | degradation curves | **done (Windows full-test sensitivity verified)** |
| 9 | Cross-dataset (NF-UNSW-NB15-v2) | transfer results | **done (2.39M flows evaluated; 14.22x RF / 6.52x LGBM entropy surge)** |
| 10 | Ablation & efficiency | ablation table, overhead | **done (Windows E2E 106k-143k flows/s RF; negative trust-score ablation documented)** |
| 11 | Reproducibility & manuscript | repo + draft | **done (figures, tables, main.tex, MANUSCRIPT.md, RUN_PROVENANCE.md)** |

All phases 1–11 are fully implemented, executed, and empirically verified on the full-scale datasets (NF-ToN-IoT-v2 and NF-UNSW-NB15-v2). See `docs/training_and_results_report.md` for complete results.

---

## 7. Training process

- **Models:** Logistic Regression (linear reference), Random Forest (strong tabular
  baseline), LightGBM (gradient-boosted; memory-friendly on CPU). MLP optional.
- **Tasks:** binary (benign vs attack) and multiclass (benign + known attack
  families, with `dos` and `injection` held out as unknown).
- **Seeds:** `{42}` on the full 16.94M Windows run, paired with 500-replicate host-pair cluster bootstrap 95% CIs (`{13, 42, 2024}` used during 2M Mac dev).
- **Class imbalance:** `class_weight=balanced` (rare classes: ransomware ~3.4K,
  mitm ~7.7K; documented as destabilizing for multiclass LightGBM).
- **Fit discipline:** preprocessing fitted once on the train partition and reused;
  thresholds tuned only on train/validation.
- **Artefacts:** for every (model, task, seed, partition) the probability matrix,
  predictions, true labels, and row indices are saved to `outputs/predictions/`
  as compressed `.npz`. All later analysis reads these — nothing is recomputed ad hoc.

### Compute

Runs entirely on **CPU** — no GPU required. The active full-scale benchmark ran on **Windows 11 (8 logical cores, 7.65 GB usable RAM, Python 3.11.9)**; Mac dev runs used Apple M4 (16 GB RAM). Memory is controlled by float32 downcast and chunked reads (`io.py`). Deep ensembles / MLP were not evaluated.

---

## 8. How to run

### 8.1 Environment (one-time)

```bash
cd /Users/gopim/TRUST-DEF
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .            # installs the package + deps from pyproject/requirements
```

> Note: the current interpreter is Python 3.9.6 and is supported. Python 3.11+ is
> recommended later for faster Apple-Silicon LightGBM wheels.

### 8.2 Run the pipeline

```bash
# full sequence
python -m trust_def.run all --config configs/nf_ton_iot_v2.yaml

# or stage by stage
python -m trust_def.run audit        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run split        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run preprocess   --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run train        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run evaluate     --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run calibrate    --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run uncertainty  --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run drift        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run unknown      --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run riskcoverage --config configs/nf_ton_iot_v2.yaml

# Phase 8-10
python -m trust_def.run robustness   --config configs/nf_ton_iot_v2.yaml --model random_forest --task binary
python -m trust_def.run ablation     --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run efficiency   --config configs/nf_ton_iot_v2.yaml
# cross-dataset (after downloading the target NF-v2 dataset):
python -m trust_def.run crossdataset --config configs/nf_ton_iot_v2.yaml \
    --target-config configs/nf_unsw_nb15_v2.yaml --model random_forest --task binary
```

### 8.3 Development vs full run

- **Dev run (fast, recommended first):** keep `split.dev_subsample_rows: 2000000`
  in the config. Confirms every stage produces artefacts in minutes.
- **Full run (reportable numbers):** set `split.dev_subsample_rows: null`.

### 8.4 Tests and figures

```bash
pytest -q                               # 65 tests: leakage safety, tie-aware policy, reservoir sampling, provenance, bootstrap
jupyter notebook notebooks/figures.ipynb  # renders figures from outputs/ only
```

### 8.5 Where results land

```
data/manifests/     audit report, split manifests (indices + human-readable JSON)
data/processed/     fitted preprocessor, saved models, feature schema
outputs/predictions/ per-run probability vectors (.npz)
outputs/metrics/    detection, calibration, uncertainty, drift, unknown, risk-coverage JSON
outputs/figures/    figures rendered from the above
```

---

## 9. Reproducibility guarantees

- Single config is the source of truth for schema, leakage policy, splits, seeds.
- Leakage policy applied in one place (`config.model_features`) and unit-tested.
- Grouped split guarantees no host-pair straddles partitions (unit-tested).
- Held-out attack classes never appear in known partitions (unit-tested).
- Preprocessing fit-on-train-only (unit-tested).
- Every run records seeds, library versions, dataset SHA-256.
- Figures/tables generated only from saved artefacts.

---

## 10. Threats to validity (summary; full list in `threat_model.md`)

Benchmark realism, dataset artefacts, label noise, cross-dataset feature-semantic
mismatch, synthetic-perturbation realism, unknown-class ≠ real zero-day, covariate
shift ≠ confirmed concept drift, calibration drift under shift, weighted-score
design risk, forensic-hash limits (detects record tampering, not sensor
authenticity), simulated (not deployed) response policy.

---

## 11. Application context (stated responsibly)

The framework is **potentially relevant** to trustworthy AI for cyber defence and
automated security assessment. Evaluation uses public benchmarks only; **no claim**
is made of operational readiness for defence networks, nor of any sponsorship or
access to classified systems.
