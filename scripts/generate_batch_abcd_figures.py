"""Generate publication-grade Batch A/B/C figures (fig11–fig14) as PDF + 300-DPI PNG."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def _save(fig, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf")
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ba = json.loads((MET / "batch_a_fixes_NF-ToN-IoT-v2.json").read_text())
    bb = json.loads((MET / "batch_b_lofo_NF-ToN-IoT-v2.json").read_text())
    bc = json.loads((MET / "batch_c_multiseed_neural_NF-ToN-IoT-v2.json").read_text())
    fr = json.loads((MET / "flow_rag_soc_NF-ToN-IoT-v2.json").read_text())

    # ------------------------------------------------------------------
    # fig11: Leave-One-Family-Out (LOFO) OOD AUROC & Benign Absorption
    # ------------------------------------------------------------------
    aa_ref = ba["matched_control_split_vs_approach_a"]["approach_a_zero_overlap"]
    fams = ["dos+injection", "ddos", "password", "scanning"]
    rf_ood = [
        aa_ref["rf_multi"]["ood_entropy_auroc"],
        bb["families"]["ddos"]["models"]["rf_multi"]["ood_entropy"]["auroc"],
        bb["families"]["password"]["models"]["rf_multi"]["ood_entropy"]["auroc"],
        bb["families"]["scanning"]["models"]["rf_multi"]["ood_entropy"]["auroc"],
    ]
    sq_ood = [
        aa_ref["lgbm_sqrt_multi"]["ood_entropy_auroc"],
        bb["families"]["ddos"]["models"]["lgbm_sqrt_multi"]["ood_entropy"]["auroc"],
        bb["families"]["password"]["models"]["lgbm_sqrt_multi"]["ood_entropy"]["auroc"],
        bb["families"]["scanning"]["models"]["lgbm_sqrt_multi"]["ood_entropy"]["auroc"],
    ]
    rf_abs = [
        aa_ref["rf_multi"]["benign_absorption"] * 100,
        bb["families"]["ddos"]["models"]["rf_multi"]["benign_absorption"] * 100,
        bb["families"]["password"]["models"]["rf_multi"]["benign_absorption"] * 100,
        bb["families"]["scanning"]["models"]["rf_multi"]["benign_absorption"] * 100,
    ]
    sq_abs = [
        aa_ref["lgbm_sqrt_multi"]["benign_absorption"] * 100,
        bb["families"]["ddos"]["models"]["lgbm_sqrt_multi"]["benign_absorption"] * 100,
        bb["families"]["password"]["models"]["lgbm_sqrt_multi"]["benign_absorption"] * 100,
        bb["families"]["scanning"]["models"]["lgbm_sqrt_multi"]["benign_absorption"] * 100,
    ]

    x = np.arange(len(fams))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.55))
    b1 = ax1.bar(x - w / 2, rf_ood, w, label="RF (multi)", color="#2b6cb0")
    b2 = ax1.bar(x + w / 2, sq_ood, w, label="sqrt-LGBM (multi)", color="#2f855a")
    ax1.axhline(0.5, color="#c53030", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(fams, rotation=12, ha="right")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Held-out OOD Entropy AUROC")
    ax1.set_title("(a) OOD Ranking Across Held-Out Families", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)

    b3 = ax2.bar(x - w / 2, rf_abs, w, label="RF (multi)", color="#2b6cb0")
    b4 = ax2.bar(x + w / 2, sq_abs, w, label="sqrt-LGBM (multi)", color="#2f855a")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fams, rotation=12, ha="right")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Silent Benign Absorption (%)")
    ax2.set_title("(b) Unseen Attacks Predicted as Benign", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig11_lofo_generalization")

    # ------------------------------------------------------------------
    # fig12: Matched-Size Control (Overlap Kept) vs. Approach A (Zero Overlap)
    # ------------------------------------------------------------------
    ct = ba["matched_control_split_vs_approach_a"]["control_matched_with_overlap"]
    labels = ["RF OOD\nAUROC", "RF Rec.\n@5% FPR", "RF Benign\nAbsorp.", "sqrt-LGBM\nOOD AUROC", "sqrt-LGBM\nRec.@5%", "sqrt-LGBM\nBen. Abs."]
    ovlp = [
        ct["rf_multi"]["ood_entropy_auroc"],
        ct["rf_multi"]["ood_recall_val5pct"],
        ct["rf_multi"]["benign_absorption"],
        ct["lgbm_sqrt_multi"]["ood_entropy_auroc"],
        ct["lgbm_sqrt_multi"]["ood_recall_val5pct"],
        ct["lgbm_sqrt_multi"]["benign_absorption"],
    ]
    zero = [
        aa_ref["rf_multi"]["ood_entropy_auroc"],
        aa_ref["rf_multi"]["ood_recall_val5pct"],
        aa_ref["rf_multi"]["benign_absorption"],
        aa_ref["lgbm_sqrt_multi"]["ood_entropy_auroc"],
        aa_ref["lgbm_sqrt_multi"]["ood_recall_val5pct"],
        aa_ref["lgbm_sqrt_multi"]["benign_absorption"],
    ]
    xc = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    b1 = ax.bar(xc - w / 2, ovlp, w, label="Matched Control (overlap kept)", color="#dd6b20")
    b2 = ax.bar(xc + w / 2, zero, w, label="Approach A (zero pair overlap)", color="#2b6cb0")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / Proportion")
    ax.set_title("Matched-Size & Class-Ratio Control: Effect of Host-Pair Overlap Isolation", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    _save(fig, "fig12_matched_control_vs_approach_a")

    # ------------------------------------------------------------------
    # fig13: Constrained FGSM & PGD5 Evasion vs. Mahalanobis OOD Flag Rate
    # ------------------------------------------------------------------
    adv = ba["adversarial_constrained_evasion"]
    eps_vals = [0.0, 0.05, 0.1, 0.2, 0.5]
    fgsm_rec = [adv["clean"]["attack_recall"] * 100] + [adv["fgsm"][str(e)]["attack_recall"] * 100 for e in eps_vals[1:]]
    pgd_rec = [adv["clean"]["attack_recall"] * 100] + [adv["pgd5"][str(e)]["attack_recall"] * 100 for e in eps_vals[1:]]
    fgsm_maha = [adv["clean"]["maha_flag_rate"] * 100] + [adv["fgsm"][str(e)]["maha_flag_rate"] * 100 for e in eps_vals[1:]]
    pgd_maha = [adv["clean"]["maha_flag_rate"] * 100] + [adv["pgd5"][str(e)]["maha_flag_rate"] * 100 for e in eps_vals[1:]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.45))
    ax1.plot(eps_vals, fgsm_rec, "-o", color="#dd6b20", linewidth=2.0, label="FGSM Attack Recall")
    ax1.plot(eps_vals, pgd_rec, "-s", color="#c53030", linewidth=2.0, label="PGD-5 Attack Recall")
    ax1.plot(eps_vals, pgd_maha, "--^", color="#2b6cb0", linewidth=1.8, label="Mahalanobis Flag Rate (PGD-5)")
    for xv, yv in zip(eps_vals, pgd_rec):
        ax1.text(xv, yv + 3.0, f"{yv:.1f}%", ha="center", fontsize=7.0, color="#c53030")
    ax1.set_xlabel(r"Perturbation Budget $\varepsilon$ (standardized, train-clipped)")
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(-5, 114)
    ax1.set_title("(a) Constrained Evasion (FT-T/bin, n=5,000)", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.5)

    # Panel (b): Gaussian noise & missingness corruption (RF vs LGBM vs FT-T)
    scens = ["clean", "gauss_noise_0.2", "gauss_noise_0.5", "gauss_noise_1.0", "missing_0.2", "missing_0.5"]
    slabs = ["Clean", "Gauss\n0.2", "Gauss\n0.5", "Gauss\n1.0", "Miss\n20%", "Miss\n50%"]
    c_sc = ba["telemetry_corruption_3models"]["scenarios"]
    xs = np.arange(len(scens))
    ax2.plot(xs, [c_sc[s]["random_forest_bin"]["mcc"] for s in scens], "-o", color="#2b6cb0", lw=1.9, label="RF/bin")
    ax2.plot(xs, [c_sc[s]["lightgbm_bin"]["mcc"] for s in scens], "-s", color="#2f855a", lw=1.9, label="LGBM/bin")
    ax2.plot(xs, [c_sc[s]["ft_transformer_bin"]["mcc"] for s in scens], "-^", color="#805ad5", lw=1.9, label="FT-T/bin")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabs)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Binary MCC")
    ax2.set_title("(b) Telemetry Corruption (std. space, n=25k)", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig13_adversarial_pgd_vs_maha")

    # ------------------------------------------------------------------
    # fig14: Flow-RAG Auto-Override Delta vs. 3-Seed Neural & Deep Ensemble
    # ------------------------------------------------------------------
    t1_names = ["FT-T\n(multi, 50k)", "Flow-Text\n(multi, 50k)", "RF\n(multi, 200k)", "sqrt-LGBM\n(multi, 200k)"]
    deltas = [
        fr["cascades"][0]["deferred_acc_delta"] * 100,
        fr["cascades"][1]["deferred_acc_delta"] * 100,
        ba["flow_rag_on_best_models"]["cascades"]["random_forest_multi"]["deferred_acc_delta"] * 100,
        ba["flow_rag_on_best_models"]["cascades"]["lgbm_sqrt_multi"]["deferred_acc_delta"] * 100,
    ]
    colors = ["#2f855a" if d >= 0 else "#c53030" for d in deltas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    xt = np.arange(len(t1_names))
    bars = ax1.bar(xt, deltas, width=0.58, color=colors)
    ax1.axhline(0.0, color="black", linewidth=0.9)
    for bar, d in zip(bars, deltas):
        va = "bottom" if d >= 0 else "top"
        off = 0.8 if d >= 0 else -0.8
        ax1.text(bar.get_x() + bar.get_width() / 2, d + off, f"{d:+.1f} pp", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax1.set_xticks(xt)
    ax1.set_xticklabels(t1_names)
    ax1.set_ylim(-28, 19)
    ax1.set_ylabel("Deferred Accuracy Delta (Tier 3 − Tier 1, pp)")
    ax1.set_title("(a) Flow-RAG Auto-Override: Weak vs. Best Tier 1", pad=16)

    # Panel (b): 3-seed neural mean±std vs 3-member Deep Ensemble (MCC & OOD AUROC)
    nkeys = ["ft_transformer/binary", "ft_transformer/multiclass", "flow_text_clip/multiclass"]
    nlabs = ["FT-T\n(bin)", "FT-T\n(multi)", "Flow-Text\n(multi)"]
    s3_ood = [bc["summary_3seed"][k]["ood_entropy_auroc"]["mean"] for k in nkeys]
    s3_ood_sd = [bc["summary_3seed"][k]["ood_entropy_auroc"]["std"] for k in nkeys]
    ens_ood = [bc["deep_ensemble_3member"][k]["ood_entropy_auroc"] for k in nkeys]
    ens_mi = [bc["deep_ensemble_3member"][k]["ood_epistemic_mi_auroc"] for k in nkeys]

    xn = np.arange(len(nlabs))
    w3 = 0.26
    e1 = ax2.bar(xn - w3, s3_ood, w3, yerr=s3_ood_sd, capsize=2.5, label="3-Seed Mean±Sd", color="#4a5568")
    e2 = ax2.bar(xn, ens_ood, w3, label="Ensemble Total Ent.", color="#2b6cb0")
    e3 = ax2.bar(xn + w3, ens_mi, w3, label="Ensemble Epist. MI", color="#805ad5")
    for bars in (e1, e2, e3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.022, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(xn)
    ax2.set_xticklabels(nlabs)
    ax2.set_ylim(0.60, 0.98)
    ax2.set_ylabel("Held-Out OOD AUROC (dos+inj)")
    ax2.set_title("(b) 3-Seed Neural vs. 3-Member Deep Ensemble", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.0)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig14_rag_override_and_ensemble")

    print("Generated fig11–fig14 in", FIG)


if __name__ == "__main__":
    main()
