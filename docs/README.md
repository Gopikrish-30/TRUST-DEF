# TRUST-DEF Documentation

Start here. These documents fully describe the project and supersede the original
proposal (`TRUST-DEF_End_to_End_Research_Plan.md`, removed).

| Document | Purpose |
|---|---|
| [`training_and_results_report.md`](training_and_results_report.md) | **Master Results Report.** Complete end-to-end training results on 16.94M primary and 2.39M transfer flows, empirical proofs of H1–H4, cross-dataset transfer, ablation study, and directory map. |
| [`research_overview.md`](research_overview.md) | **Main research doc.** Problem, novelty vs prior work, dataset, architecture, end-to-end process, training, and execution steps. |
| [`setup_and_training.md`](setup_and_training.md) | **Setup & training guide.** Prerequisites, Windows/macOS/Linux install, dataset download, running the full pipeline, memory tuning. |
| [`data_dictionary.md`](data_dictionary.md) | All 43 NetFlow features, the two labels, the leakage policy (→ 37 model features), and preprocessing. |
| [`threat_model.md`](threat_model.md) | In-scope / out-of-scope assumptions and every claim-bounding caveat. |
| [`experiment_protocol.md`](experiment_protocol.md) | Per-experiment protocol: which module, which partitions, which metrics. |

New to the project / setting up a training machine? Start with
[`setup_and_training.md`](setup_and_training.md).

Quick run:

```bash
source .venv/bin/activate
python -m trust_def.run all --config configs/nf_ton_iot_v2.yaml
pytest -q
```

See `research_overview.md` §8 for the full run guide (dev vs full dataset).
