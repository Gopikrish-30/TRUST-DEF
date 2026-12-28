"""Unit tests for Tier-3 Flow-RAG & 3-Tier Selective SOC Cascade."""
from __future__ import annotations

import numpy as np

from trust_def.flow_rag import (
    FlowRAGIndex,
    benchmark_evidence_log,
    build_triage_card,
    evaluate_rag_ood,
    verify_card_faithfulness,
)


def test_flow_rag_retrieval_ood_and_faithfulness(tmp_path):
    rng = np.random.default_rng(0)
    feats = [f"f{i}" for i in range(6)]
    X_ben = rng.normal(0.0, 0.5, size=(300, 6)).astype(np.float32)
    X_atk = rng.normal(3.0, 0.5, size=(200, 6)).astype(np.float32)
    X_tr = np.vstack([X_ben, X_atk])
    y_tr = np.array(["Benign"] * 300 + ["ddos"] * 200)

    idx = FlowRAGIndex.fit(X_tr, y_tr, feats, max_ref_rows=500, k=7, seed=42)
    q_in = rng.normal(0.0, 0.5, size=(60, 6)).astype(np.float32)
    q_val = rng.normal(0.0, 0.5, size=(60, 6)).astype(np.float32)
    q_ood = rng.normal(8.0, 0.5, size=(40, 6)).astype(np.float32)

    r_in = idx.retrieve(q_in)
    r_val = idx.retrieve(q_val)
    r_ood = idx.retrieve(q_ood)
    assert (r_in["vote_pred"] == "Benign").mean() > 0.95
    sep = evaluate_rag_ood(r_in["mean_distance"], r_ood["mean_distance"], r_val["mean_distance"])
    assert sep["auroc"] > 0.99

    card = build_triage_card(
        event_id="ev-0",
        x_std=q_ood[0],
        feature_names=feats,
        model_pred="ddos",
        model_conf=0.61,
        uncertainty=0.82,
        drift_score=45.2,
        rag_mean_dist=float(r_ood["mean_distance"][0]),
        rag_vote_pred=str(r_ood["vote_pred"][0]),
        rag_vote_conf=float(r_ood["vote_conf"][0]),
        conformal_set=["ddos", "Benign"],
        kb_description="Test KB entry.",
    )
    assert verify_card_faithfulness(card, q_ood[0], feats, expected_pred="ddos") is True
    assert verify_card_faithfulness(card, q_ood[0], feats, expected_pred="Benign") is False

    # Tamper-evident EvidenceLog integration check.
    ev = benchmark_evidence_log(tmp_path / "rag_soc.jsonl", [card] * 5)
    assert ev["chain_ok"] is True and ev["n_records"] == 5
