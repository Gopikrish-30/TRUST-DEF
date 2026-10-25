# TRUST-DEF — Setup & Full-Training Guide

Complete, cross-platform instructions to set up the environment and run the
**full-scale** TRUST-DEF pipeline (all 16,940,496 flows), on **Windows**,
**macOS**, or **Linux**. This is the document to follow when moving to a dedicated
training machine.

Contents:
1. Prerequisites
2. Get the code and the dataset
3. Environment setup (Windows / macOS / Linux)
4. Verify the install
5. Configure for a full run (dev vs full)
6. Run the full pipeline
7. Hardware guidance & memory tuning
8. Outputs and where results land
9. Cross-dataset (Phase 9) extra step
10. Troubleshooting
11. Reproducibility checklist

---

## 1. Prerequisites

| Requirement | Minimum | Recommended | Notes |
|---|---|---|---|
| Python | 3.9 | **3.11** | 3.11 has faster wheels for LightGBM/NumPy on all platforms |
| RAM | 16 GB | **32 GB+** | Full-dataset RandomForest is memory-hungry (see §7) |
| Free disk | 15 GB | 30 GB+ | 2.7 GB dataset + models (RF can be ~1–8 GB) + outputs |
| CPU | 4 cores | 8–16 cores | Tree models parallelise with `n_jobs=-1`; **no GPU needed** |
| OS | Win 10 / macOS 12 / Ubuntu 20.04 | latest | all supported |
| Tools | `git`, internet for pip | — | dataset download is manual (gated) |

**GPU is not required.** The entire pipeline (Logistic Regression, Random Forest,
LightGBM, calibration, uncertainty, drift, trust policy, robustness, ablation,
efficiency) runs on CPU.

Install Python if needed:
- **Windows:** download from <https://www.python.org/downloads/> and **tick
  "Add python.exe to PATH"** during install. Or `winget install Python.Python.3.11`.
- **macOS:** `brew install python@3.11` (or use the system python3).
- **Linux:** `sudo apt install python3.11 python3.11-venv python3-pip`.

---

## 2. Get the code and the dataset

### 2.1 Code
Copy the whole `TRUST-DEF/` folder to the training machine (git clone, zip, or USB).
Do **not** rely on copying `.venv/` — recreate it per machine (§3).

### 2.2 Dataset (manual, gated academic download)
The dataset is **not** redistributed with the code. Download **NF-ToN-IoT-v2** from:

> <https://staff.itee.uq.edu.au/marius/NIDS_datasets/> → **NetFlow V2 Datasets** tab
> → **NF-ToN-IoT-v2** (academic research use; cite Sarhan et al. 2022)

It arrives as a UQ BagIt bag. Place the CSV so the path matches the config:

```
data/raw/NF-ToN-IoT-v2.csv
```

(Optionally keep the BagIt metadata in `data/raw/NF-ToN-IoT-v2_provenance/`.)

**Verify integrity** against the official SHA-1 in the bag's `manifest-sha1.txt`:

- macOS/Linux: `shasum -a 1 data/raw/NF-ToN-IoT-v2.csv`
- Windows (PowerShell): `Get-FileHash -Algorithm SHA1 data\raw\NF-ToN-IoT-v2.csv`

Expected: `c0e014512c9a825146c52982d3cf12d3fce1ccc9`

---

## 3. Environment setup

Run these from the repository root (`TRUST-DEF/`).

### 3.1 Windows (PowerShell)

```powershell
# from the TRUST-DEF folder
py -3.11 -m venv .venv            # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

If PowerShell blocks activation (`running scripts is disabled`), either use the
Command Prompt variant below, or allow scripts for your user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3.2 Windows (Command Prompt `cmd.exe`)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e .
```

### 3.3 macOS / Linux (bash/zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

> `pip install -e .` installs the `trust_def` package in editable mode plus all
> dependencies from `pyproject.toml` / `requirements.txt` (numpy, pandas, pyarrow,
> scikit-learn, scipy, lightgbm, xgboost, matplotlib, pyyaml, joblib, tqdm, pytest).

**LightGBM note (Windows):** the pip wheel is self-contained on recent versions. If
you hit a load error for `lib_lightgbm.dll`, install the MSVC runtime
(<https://aka.ms/vs/17/release/vc_redist.x64.exe>) and reinstall: `pip install --force-reinstall lightgbm`.

---

## 4. Verify the install

```bash
# all platforms (venv activated)
pytest -q                 # expect: 39 passed
python -c "import trust_def, lightgbm, sklearn; print('import OK')"
```

Then a fast smoke test of the pipeline on a small subsample (minutes):

```bash
python -m trust_def.run audit --config configs/nf_ton_iot_v2.yaml
```

The audit prints `rows=16940496 duplicates=0` and writes
`data/manifests/audit_NF-ToN-IoT-v2.json`. If the row count matches, the dataset is
correctly placed.

---

## 5. Configure for a full run

Open `configs/nf_ton_iot_v2.yaml`. The single switch that controls dev vs full is:

```yaml
split:
  dev_subsample_rows: 2000000     # DEV: fast 2M-row subsample
```

- **Dev run (default):** leave as `2000000`. Full pipeline in ~15–25 min. Use this
  first on any new machine to confirm every stage works.
- **FULL run (reportable numbers):** set it to `null`:

```yaml
split:
  dev_subsample_rows: null        # FULL: all 16,940,496 flows
```

Other knobs you may tune for compute (all in the same config):
- `seeds.values` — fewer seeds = faster (e.g. `[42]` for a single run).
- `models.random_forest.n_estimators` — lower (e.g. 100) to cut RF time/memory.
- `models.*.enabled` — disable a model to skip it.

---

## 6. Run the full pipeline

### 6.1 One command (recommended)

```bash
python -m trust_def.run all --config configs/nf_ton_iot_v2.yaml
```

`all` runs: audit → split → preprocess → train → evaluate → calibrate →
uncertainty → drift → unknown → riskcoverage → robustness → ablation → efficiency.
(Cross-dataset is skipped unless you pass `--target-config`; see §9.)

### 6.2 Stage by stage (useful on constrained machines)

```bash
python -m trust_def.run audit        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run split        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run preprocess   --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run train        --config configs/nf_ton_iot_v2.yaml   # longest
python -m trust_def.run evaluate     --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run calibrate    --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run uncertainty  --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run drift        --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run unknown      --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run riskcoverage --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run robustness   --config configs/nf_ton_iot_v2.yaml --model random_forest --task binary
python -m trust_def.run ablation     --config configs/nf_ton_iot_v2.yaml
python -m trust_def.run efficiency   --config configs/nf_ton_iot_v2.yaml
```

### 6.3 Expected wall-clock (rough)

Measured on Apple M4 (10 cores, 16 GB), 2M-row dev subsample: full pipeline
~15–25 min, training ~19 min of that. The **full 16.9M-row run is ~8–14× the
training rows**, so expect roughly **3–6 hours**, dominated by RandomForest fits.
Actual time depends heavily on CPU cores and RAM. Reducing seeds or RF trees cuts
this substantially.

### 6.4 Run in the background (long full runs)

- **macOS/Linux:** `nohup python -m trust_def.run all --config configs/nf_ton_iot_v2.yaml > run.log 2>&1 &`
- **Windows (PowerShell):** `Start-Process -NoNewWindow python "-m trust_def.run all --config configs/nf_ton_iot_v2.yaml" -RedirectStandardOutput run.log`

---

## 7. Hardware guidance & memory tuning

The constraint is **RAM, not compute**. At 2M rows the RandomForest *multiclass*
model was ~795 MB on disk; at the full ~10M train rows RF memory can become the
bottleneck on a 16 GB machine.

If you hit `MemoryError` or heavy swapping during `train`:

1. **Prefer LightGBM** — at 2M rows it was 26 MB and similarly accurate. Disable RF:
   ```yaml
   models:
     random_forest: { enabled: false }
   ```
2. **Fewer RF trees:** `models.random_forest.n_estimators: 100`.
3. **Fewer seeds:** `seeds.values: [42]`.
4. **Subsample the full set:** e.g. `dev_subsample_rows: 5000000` (5M stratified)
   is a defensible large run that still fits 16 GB.
5. **Close other apps**; ensure swap/page-file is enabled.

On a machine with **32 GB+ RAM and 8–16 cores**, the full run with all three models
and three seeds is comfortable.

---

## 8. Outputs and where results land

```
data/manifests/     audit_*.json, splits_*.json + splits_*.npz (indices)
data/processed/     preprocessor_*.joblib, feature_schema_*.json, models/*.joblib
outputs/predictions/ per (model,task,seed,partition) probability vectors (.npz)
outputs/metrics/    detection, calibration, uncertainty, drift, unknown_attack,
                    risk_coverage, robustness, ablation, efficiency, cross_dataset *.json
outputs/figures/    figures rendered from the above (via the notebook)
```

Render figures from stored artefacts only:

```bash
jupyter notebook notebooks/figures.ipynb
```

(Install Jupyter first if needed: `pip install jupyter`.)

---

## 9. Cross-dataset (Phase 9) — optional extra

To test transfer to another dataset in the **same 43-feature NetFlow v2 schema**:

1. Download **NF-UNSW-NB15-v2** (same UQ page) to `data/raw/NF-UNSW-NB15-v2.csv`.
2. Train on the primary dataset first (§6).
3. Run the transfer (binary transfers cleanly; multiclass only for shared classes):

```bash
python -m trust_def.run crossdataset \
  --config configs/nf_ton_iot_v2.yaml \
  --target-config configs/nf_unsw_nb15_v2.yaml \
  --model random_forest --task binary
```

A schema guard aborts with a clear message if the target lacks any required column.

---

## 10. Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `ModuleNotFoundError: trust_def` | venv not activated, or `pip install -e .` not run |
| `FileNotFoundError: .../NF-ToN-IoT-v2.csv` | dataset not at `data/raw/` or wrong `dataset.raw_csv` in config |
| audit rows ≠ 16940496 | wrong/truncated file; re-download and re-verify SHA-1 |
| PowerShell: *running scripts is disabled* | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `cmd.exe` |
| LightGBM `cannot load lib_lightgbm.dll` (Windows) | install MSVC redist, `pip install --force-reinstall lightgbm` |
| `MemoryError` during train | see §7 (prefer LightGBM, fewer trees/seeds, subsample) |
| `Split indices not found` | run the `split` stage before `preprocess`/`train` |
| `Run 'train' first` (robustness/efficiency) | run `train` before Phase 8–10 stages |
| overflow / `invalid value in matmul` warning | cosmetic (extreme NetFlow rate features); results unaffected |
| run is very slow | lower `seeds`, `n_estimators`, or `dev_subsample_rows` |

---

## 11. Reproducibility checklist (record these for the paper)

- Dataset SHA-256/SHA-1 (printed by `audit`).
- `seeds.values` used and `split.dev_subsample_rows` (full = `null`).
- Library versions: `pip freeze > requirements.lock.txt`.
- OS, CPU model, core count, RAM (the `efficiency` stage captures hardware too).
- The exact config file (`configs/nf_ton_iot_v2.yaml`) — it is the single source of
  truth for schema, leakage policy, splits, and model hyperparameters.
- Split manifests in `data/manifests/` (indices + human-readable JSON).

All tables/figures must be generated from `outputs/`, never hand-entered.
