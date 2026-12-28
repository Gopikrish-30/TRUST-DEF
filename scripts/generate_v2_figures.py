"""Generate publication-ready Neurocomputing v2 figures (fig7 to fig10).

Reads STRICTLY from verified JSON outputs (no hard-coded metrics):
  * outputs/metrics/final_results_manifest.json
  * outputs/metrics/final_controls_NF-ToN-IoT-v2.json
  * outputs/metrics/option2_results_NF-ToN-IoT-v2.json
  * outputs/metrics/flow_rag_soc_NF-ToN-IoT-v2.json

Outputs 300-DPI PNG + vector PDF into outputs/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.6,
    "lines.linewidth": 1.7,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
})

METRICS = Path("outputs/metrics")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _load(name: str):
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def _bar_labels(ax, bars, fmt="{:.3f}", dy=0.015, fontsize=7.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize)


def make_fig7_unified_multiclass() -> None:
    fc = _load("final_controls_NF-ToN-IoT-v2.json")
    o2 = _load("option2_results_NF-ToN-IoT-v2.json")
    fm = _load("final_results_manifest.json")

    # Stage 3 balanced multiclass baselines (3-seed mean from final_results_manifest)
    def _s3_row(model: str):
        key = f"{model}/multiclass"
        ind = fm["multi_seed_summary"]["in_distribution_test"][key]
        unk = fm["multi_seed_summary"]["unknown_holdout"][key]
        return {
            "mcc": ind["mcc"]["mean"],
            "error_entropy_auroc": ind["error_entropy_auroc"]["mean"],
            "unknown_auroc_entropy": unk["unknown_auroc_entropy"]["mean"],
        }

    # sqrt & none LightGBM 3-seed means from final_controls
    def _lgb_mode(mode: str):
        rows = [r["eval"] for r in fc["lgbm_multiclass_weight_ablation"] if r["weight_mode"] == mode]
        return (
            float(np.mean([r["detection"]["mcc"] for r in rows])),
            float(np.mean([r["error_detection"]["entropy_auroc"] for r in rows])),
            float(np.mean([r["heldout_ood"]["entropy"]["auroc"] for r in rows])),
        )

    rf_s3 = _s3_row("random_forest")
    lgb_bal = _s3_row("lightgbm")
    lgb_none = _lgb_mode("none")
    lgb_sqrt = _lgb_mode("sqrt")

    o2_map = {(m["model"], m["task"]): m["eval"] for m in o2["models"]}
    ft_map = {m["variant"]: m["eval"] for m in o2["flow_text"]}

    labels = [
        "RF\n(bal.)",
        "LGBM\n(bal. S3)",
        "LGBM\n(none)",
        "LGBM\n(sqrt fix)",
        "FT-Trans.\n(multi)",
        "Evid.\nFT-T",
        "Flow-Text\nCLIP",
    ]
    mcc = [
        rf_s3["mcc"],
        lgb_bal["mcc"],
        lgb_none[0],
        lgb_sqrt[0],
        o2_map[("ft_transformer", "multiclass")]["detection"]["mcc"],
        o2_map[("evidential_ftt", "multiclass")]["detection"]["mcc"],
        ft_map["flow_text_clip"]["detection"]["mcc"],
    ]
    err_auc = [
        rf_s3["error_entropy_auroc"],
        lgb_bal["error_entropy_auroc"],
        lgb_none[1],
        lgb_sqrt[1],
        o2_map[("ft_transformer", "multiclass")]["error_detection"]["entropy"]["auroc"],
        o2_map[("evidential_ftt", "multiclass")]["error_detection"]["entropy"]["auroc"],
        ft_map["flow_text_clip"]["error_detection"]["entropy"]["auroc"],
    ]
    ood_auc = [
        rf_s3["unknown_auroc_entropy"],
        lgb_bal["unknown_auroc_entropy"],
        lgb_none[2],
        lgb_sqrt[2],
        o2_map[("ft_transformer", "multiclass")]["heldout_ood"]["energy"]["auroc"],
        o2_map[("evidential_ftt", "multiclass")]["heldout_ood"]["evidential_vacuity"]["auroc"],
        ft_map["flow_text_clip"]["heldout_ood"]["neg_max_cosine"]["auroc"],
    ]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    b1 = ax.bar(x - w, mcc, w, label="MCC (1.21M test)", color="#0072B2", edgecolor="black", linewidth=0.45)
    b2 = ax.bar(x, err_auc, w, label="Error Detection AUROC (Entropy)", color="#009E73", edgecolor="black", linewidth=0.45, hatch="//")
    b3 = ax.bar(x + w, ood_auc, w, label="Held-Out OOD AUROC (best per model)", color="#E69F00", edgecolor="black", linewidth=0.45, hatch="..")
    _bar_labels(ax, b1, fmt="{:.2f}", dy=0.012, fontsize=6.9)
    _bar_labels(ax, b2, fmt="{:.2f}", dy=0.012, fontsize=6.9)
    _bar_labels(ax, b3, fmt="{:.2f}", dy=0.012, fontsize=6.9)

    ax.axhline(0.5, color="#D55E00", linestyle=":", linewidth=1.1, label="Random Ranking (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0.0, 1.16])
    ax.set_ylabel("Score / AUROC")
    ax.set_title("Unified Multiclass Comparison: Classical Trees, sqrt-LightGBM Fix, Neural & Flow-Text CLIP", pad=22)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_classical_vs_neural_vs_sqrt.png", dpi=300)
    plt.savefig(FIG_DIR / "fig7_classical_vs_neural_vs_sqrt.pdf")
    plt.close()
    print("Saved fig7_classical_vs_neural_vs_sqrt")


def make_fig8_drift_aware_unsw() -> None:
    fc = _load("final_controls_NF-ToN-IoT-v2.json")
    o2 = _load("option2_results_NF-ToN-IoT-v2.json")

    rows = []
    for r in fc["classical_v2_suite"]:
        if r["task"] == "binary" and r.get("unsw_transfer"):
            rows.append((
                "RF\n(binary)" if r["model"] == "random_forest" else "LightGBM\n(binary)",
                r["unsw_transfer"]["deferral_val_5pct_entropy"] * 100,
                r["unsw_transfer"]["drift_aware_gate_unsw"]["defer_rate"] * 100,
                r["unsw_transfer"]["drift_aware_gate_unsw"]["defer_by_ood_rescued"] * 100,
            ))
    for m in o2["models"]:
        if m["task"] == "binary" and m.get("unsw_transfer"):
            rows.append((
                "FT-Trans.\n(binary)" if m["model"] == "ft_transformer" else "Evidential\nFT-T (bin.)",
                m["unsw_transfer"]["deferral_val_5pct_entropy"] * 100,
                m["unsw_transfer"]["drift_aware_gate_unsw"]["defer_rate"] * 100,
                m["unsw_transfer"]["drift_aware_gate_unsw"]["defer_by_ood_rescued"] * 100,
            ))

    labels = [r[0] for r in rows]
    ent_def = [r[1] for r in rows]
    dg_def = [r[2] for r in rows]
    rescued = [r[3] for r in rows]

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    b1 = ax.bar(x - w, ent_def, w, label="Entropy-Only Deferral (q95 val)", color="#D55E00", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x, dg_def, w, label="DriftAwareGate (MSP + Mahalanobis)", color="#0072B2", edgecolor="black", linewidth=0.5)
    b3 = ax.bar(x + w, rescued, w, label="Rescued High-Conf. Flows (MSP ok, OOD!)", color="#009E73", edgecolor="black", linewidth=0.5, hatch="//")
    _bar_labels(ax, b1, fmt="{:.1f}%", dy=1.4, fontsize=8.0)
    _bar_labels(ax, b2, fmt="{:.1f}%", dy=1.4, fontsize=8.0)
    _bar_labels(ax, b3, fmt="{:.1f}%", dy=1.4, fontsize=8.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0, 108])
    ax.set_ylabel("Share of 2.39M Foreign UNSW Flows (%)")
    ax.set_title("Cross-Network Shift Detection on NF-UNSW-NB15-v2: Fixing Binary Entropy Saturation", pad=24)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, framealpha=0.95, fontsize=7.9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_drift_aware_unsw.png", dpi=300)
    plt.savefig(FIG_DIR / "fig8_drift_aware_unsw.pdf")
    plt.close()
    print("Saved fig8_drift_aware_unsw")


def make_fig9_flow_text_ablation() -> None:
    o2 = _load("option2_results_NF-ToN-IoT-v2.json")
    ft_map = {m["variant"]: m for m in o2["flow_text"]}
    clip_ev = ft_map["flow_text_clip"]["eval"]
    ctrl_ev = ft_map["learned_proto_control"]["eval"]
    ps = ft_map["flow_text_clip"]["prompt_sensitivity"]["templates"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))

    # Panel (a): Text semantics vs learned prototype control
    metrics = ["MCC", "Macro-F1", "Cosine\nOOD AUROC", "Energy\nOOD AUROC"]
    v_clip = [
        clip_ev["detection"]["mcc"],
        clip_ev["detection"]["macro_f1"],
        clip_ev["heldout_ood"]["neg_max_cosine"]["auroc"],
        clip_ev["heldout_ood"]["energy"]["auroc"],
    ]
    v_ctrl = [
        ctrl_ev["detection"]["mcc"],
        ctrl_ev["detection"]["macro_f1"],
        ctrl_ev["heldout_ood"]["neg_max_cosine"]["auroc"],
        ctrl_ev["heldout_ood"]["energy"]["auroc"],
    ]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, v_clip, w, label="Flow-Text CLIP (BGE-small)", color="#0072B2", edgecolor="black", linewidth=0.5)
    b2 = axes[0].bar(x + w / 2, v_ctrl, w, label="Learned-Proto Control (no text)", color="#CC79A7", edgecolor="black", linewidth=0.5, hatch="//")
    _bar_labels(axes[0], b1, fmt="{:.3f}", dy=0.015, fontsize=7.6)
    _bar_labels(axes[0], b2, fmt="{:.3f}", dy=0.015, fontsize=7.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylim([0, 1.08])
    axes[0].set_ylabel("Score / AUROC")
    axes[0].set_title("(a) Effect of Frozen Text Semantics vs. No-Text Control", pad=20)
    axes[0].grid(axis="y")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2, framealpha=0.95, fontsize=7.6)

    # Panel (b): 3-template paraphrase sensitivity
    tpl_order = ["technical_netflow", "behavioral_minimal", "concise_mitre"]
    tpl_labels = ["Technical\nNetFlow", "Behavioral\nMinimal", "Concise\nMITRE"]
    tpl_ood = [ps[t]["ood_neg_cosine_auroc"] for t in tpl_order]
    tpl_zs = [ps[t]["zero_shot_unseen_overall_recall"] for t in tpl_order]
    x2 = np.arange(len(tpl_order))
    b3 = axes[1].bar(x2 - w / 2, tpl_ood, w, label="OOD AUROC (-max cos)", color="#E69F00", edgecolor="black", linewidth=0.5)
    b4 = axes[1].bar(x2 + w / 2, tpl_zs, w, label="Zero-Shot Exact Naming Recall", color="#D55E00", edgecolor="black", linewidth=0.5, hatch="..")
    _bar_labels(axes[1], b3, fmt="{:.3f}", dy=0.015, fontsize=7.8)
    _bar_labels(axes[1], b4, fmt="{:.3f}", dy=0.015, fontsize=7.8)
    axes[1].axhline(0.5, color="black", linestyle=":", linewidth=1.0, label="Random (0.50)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(tpl_labels)
    axes[1].set_ylim([0, 1.08])
    axes[1].set_ylabel("AUROC / Recall")
    axes[1].set_title("(b) Prompt-Paraphrase Sensitivity (3 Neutral Templates)", pad=20)
    axes[1].grid(axis="y")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, framealpha=0.95, fontsize=7.0)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig9_flow_text_clip_ablation.png", dpi=300)
    plt.savefig(FIG_DIR / "fig9_flow_text_clip_ablation.pdf")
    plt.close()
    print("Saved fig9_flow_text_clip_ablation")


def make_fig10_flow_rag_soc() -> None:
    rag = _load("flow_rag_soc_NF-ToN-IoT-v2.json")
    o2 = _load("option2_results_NF-ToN-IoT-v2.json")
    maha = o2["mahalanobis_feature_ood"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Non-probability OOD signals (Mahalanobis vs Flow-RAG k-NN distance)
    cats = ["Held-Out dos/inj.\n(0/256 overlap)", "Cross-Network\nNF-UNSW-NB15-v2"]
    v_maha = [maha["heldout_dos_inj"]["auroc"], maha["unsw_shift"]["auroc"]]
    v_rag = [rag["rag_knn_ood"]["heldout_dos_inj"]["auroc"], rag["rag_knn_ood"]["unsw_shift"]["auroc"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, v_maha, w, label="MahalanobisOOD (Tier 2)", color="#0072B2", edgecolor="black", linewidth=0.5)
    b2 = axes[0].bar(x + w / 2, v_rag, w, label="Flow-RAG k-NN Dist. (Tier 3)", color="#009E73", edgecolor="black", linewidth=0.5, hatch="//")
    _bar_labels(axes[0], b1, fmt="{:.3f}", dy=0.015, fontsize=8.0)
    _bar_labels(axes[0], b2, fmt="{:.3f}", dy=0.015, fontsize=8.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylim([0, 1.12])
    axes[0].set_ylabel("OOD / Shift Detection AUROC")
    axes[0].set_title("(a) Non-Probability OOD & Shift Detection", pad=20)
    axes[0].grid(axis="y")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2, framealpha=0.95, fontsize=7.6)

    # Panel (b): Deferred-queue accuracy (Tier-1 vs Tier-3 Flow-RAG neighbor vote)
    c_rows = rag["cascades"]
    c_labels = ["FT-Trans.\n(multi)", "Flow-Text\nCLIP"]
    t1_acc = [r["tier1_deferred_acc"] * 100 for r in c_rows]
    rag_acc = [r["tier3_rag_deferred_acc"] * 100 for r in c_rows]
    x2 = np.arange(len(c_rows))
    b3 = axes[1].bar(x2 - w / 2, t1_acc, w, label="Tier-1 Model Alone (Deferred)", color="#D55E00", edgecolor="black", linewidth=0.5)
    b4 = axes[1].bar(x2 + w / 2, rag_acc, w, label="Tier-3 Flow-RAG Vote (Deferred)", color="#56B4E9", edgecolor="black", linewidth=0.5, hatch="..")
    _bar_labels(axes[1], b3, fmt="{:.1f}%", dy=1.4, fontsize=8.0)
    _bar_labels(axes[1], b4, fmt="{:.1f}%", dy=1.4, fontsize=8.0)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(c_labels)
    axes[1].set_ylim([0, 108])
    axes[1].set_ylabel("Accuracy on Deferred Queue (%)")
    axes[1].set_title("(b) Tier-3 Flow-RAG Resolution on Deferred Flows", pad=20)
    axes[1].grid(axis="y")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2, framealpha=0.95, fontsize=7.6)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_flow_rag_soc_cascade.png", dpi=300)
    plt.savefig(FIG_DIR / "fig10_flow_rag_soc_cascade.pdf")
    plt.close()
    print("Saved fig10_flow_rag_soc_cascade")


def main() -> None:
    make_fig7_unified_multiclass()
    make_fig8_drift_aware_unsw()
    make_fig9_flow_text_ablation()
    make_fig10_flow_rag_soc()


if __name__ == "__main__":
    main()
