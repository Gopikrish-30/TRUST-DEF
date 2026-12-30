"""Generate 3 crisp, publication-grade Path B method figures (fig15–fig17)."""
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
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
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
    pb = json.loads((MET / "path_b_results.json").read_text())
    pv2 = json.loads((MET / "path_b_ton_qpv2.json").read_text())

    # ------------------------------------------------------------------
    # fig15: 500-Trial Expected Host-Pair Risk: Flow-CRC vs CE-CRC
    # ------------------------------------------------------------------
    alphas = [0.005, 0.01, 0.02, 0.05]
    x = np.arange(len(alphas))
    w = 0.34
    panels = [
        ("(a) ToN-IoT-v2 (QP-ZOP v1, 151 cal pairs, RF/multi)", pb["ton_qp_zop"]["exchangeability_500trials"]["rf/multiclass"]),
        ("(b) ToN-IoT-v2 (QP-ZOP v2, 4,706 cal pairs, RF/multi)", pv2["exchangeability_500trials"]["rf/multiclass"]),
        ("(c) UNSW-NB15-v2 (44 cal pairs, RF/multi)", pb["unsw_qp_zop"]["exchangeability_500trials"]["rf/multiclass"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.55))
    for ax, (title, ad) in zip(axes, panels):
        fr = [ad[str(a)]["flow_crc"]["mean_pair_risk"] for a in alphas]
        cr = [ad[str(a)]["ce_crc"]["mean_pair_risk"] for a in alphas]
        b1 = ax.bar(x - w / 2, fr, w, color="#c53030", label="Naive Flow-CRC")
        b2 = ax.bar(x + w / 2, cr, w, color="#2b6cb0", label="CE-CRC (Theorem 1)")
        # Step target line alpha
        for xi, a in zip(x, alphas):
            ax.plot([xi - 0.44, xi + 0.44], [a, a], color="#1a202c", linestyle="--", linewidth=1.2)
        ymax = max(max(fr), max(cr), max(alphas)) * 1.24
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a:.3f}" for a in alphas])
        ax.set_xlabel(r"Target host-pair risk $\alpha$")
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=8.8, pad=18)
    axes[0].set_ylabel("Mean Test Host-Pair Risk (500 trials)")
    handles, labels = axes[0].get_legend_handles_labels()
    target_line = plt.Line2D([0], [0], color="#1a202c", linestyle="--", linewidth=1.2, label=r"Bound $\mathbb{E}[L] = \alpha$")
    fig.legend(handles + [target_line], labels + [r"Target bound $\alpha$"], loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False)
    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig15_ce_crc_500trials")

    # ------------------------------------------------------------------
    # fig16: QP-ZOP v2 vs Approach A — Test Support & Coverage/Tightness
    # ------------------------------------------------------------------
    cls_order = ["ransomware", "backdoor", "xss", "mitm", "password", "ddos"]
    aa_sup = [0, 2, 6, 65, 7798, 80921]  # Official Stage 3 Approach A Table 6
    qp_sup = [pv2["split_stats"]["per_class_support"][c]["test"] for c in cls_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55))
    xc = np.arange(len(cls_order))
    b1 = ax1.bar(xc - w / 2, [max(v, 0.5) for v in aa_sup], w, color="#dd6b20", label="Approach A (unstratified)")
    b2 = ax1.bar(xc + w / 2, qp_sup, w, color="#2f855a", label="QP-ZOP v2 (quota-preserving)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.3, 1.2e6)
    for xi, av, qv in zip(xc, aa_sup, qp_sup):
        ax1.text(xi - w / 2, max(av, 0.5) * 1.25, f"{av:,}" if av > 0 else "0", ha="center", va="bottom", fontsize=6.3, rotation=90)
        ax1.text(xi + w / 2, qv * 1.25, f"{qv:,}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cls_order, rotation=15, ha="right")
    ax1.set_ylabel("Zero-Overlap Test Flows (log scale)")
    ax1.set_title("(a) Rare/Minority Test Support (0/256 Overlap)", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    # Panel (b): CE-CRC vs Flow-CRC coverage on QP-ZOP v2 (alpha=0.01 & 0.02)
    mkeys = ["rf/multiclass", "lgbm_sqrt/multiclass", "rf/binary", "lgbm/binary"]
    mlabs = ["RF\n(multi)", "sqrt-LGBM\n(multi)", "RF\n(bin)", "LGBM\n(bin)"]
    fc_cov = [pv2["exchangeability_500trials"][k]["0.01"]["flow_crc"]["mean_coverage"] * 100 for k in mkeys]
    cc_cov = [pv2["exchangeability_500trials"][k]["0.01"]["ce_crc"]["mean_coverage"] * 100 for k in mkeys]
    xm = np.arange(len(mlabs))
    b3 = ax2.bar(xm - w / 2, fc_cov, w, color="#c53030", label="Flow-CRC cov.")
    b4 = ax2.bar(xm + w / 2, cc_cov, w, color="#2b6cb0", label="CE-CRC cov. (tight)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlabs)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel(r"Mean Automation Coverage ($\alpha = 0.01$, %)")
    ax2.set_title("(b) Coverage Under Valid Cluster Risk (500 trials)", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig16_qp_zop_comparison")

    # ------------------------------------------------------------------
    # fig17: Shift-Violation Reduction (ToN val/UNSW shift) & UNSW Violation Rate
    # ------------------------------------------------------------------
    sc = pb["ton_qp_zop"]["shift_crc"]
    slabs = ["RF/bin\nval_shift", "RF/bin\nunsw_shift", "LGBM/bin\nval_shift", "LGBM/bin\nunsw_shift"]
    f_sh = [
        sc["rf/binary"]["val_shift"]["flow_crc"]["pair_uncond_risk_mean"],
        sc["rf/binary"]["unsw_shift"]["flow_crc"]["pair_uncond_risk_mean"],
        sc["lgbm/binary"]["val_shift"]["flow_crc"]["pair_uncond_risk_mean"],
        sc["lgbm/binary"]["unsw_shift"]["flow_crc"]["pair_uncond_risk_mean"],
    ]
    c_sh = [
        sc["rf/binary"]["val_shift"]["ce_crc"]["pair_uncond_risk_mean"],
        sc["rf/binary"]["unsw_shift"]["ce_crc"]["pair_uncond_risk_mean"],
        sc["lgbm/binary"]["val_shift"]["ce_crc"]["pair_uncond_risk_mean"],
        sc["lgbm/binary"]["unsw_shift"]["ce_crc"]["pair_uncond_risk_mean"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    xs = np.arange(len(slabs))
    b1 = ax1.bar(xs - w / 2, f_sh, w, color="#c53030", label="Naive Flow-CRC")
    b2 = ax1.bar(xs + w / 2, c_sh, w, color="#2b6cb0", label="CE-CRC")
    ax1.axhline(0.01, color="#1a202c", linestyle="--", linewidth=1.2, label=r"$\alpha = 0.01$")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.0032, f"{h:.4f}", ha="center", va="bottom", fontsize=6.5,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(slabs)
    ax1.set_ylim(0, 0.140)
    ax1.set_ylabel("Mean Host-Pair Risk Under Shift")
    ax1.set_title(r"(a) Shift Risk: ToN $\to$ Val & ToN $\to$ UNSW ($\alpha=0.01$)", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)

    # Panel (b): UNSW-NB15-v2 500-trial Violation Rate (%) at alpha=0.01
    um = ["rf/multiclass", "lgbm_sqrt/multiclass", "rf/binary", "lgbm/binary"]
    ul = ["RF\n(multi)", "sqrt-LGBM\n(multi)", "RF\n(bin)", "LGBM\n(bin)"]
    fv = [pb["unsw_qp_zop"]["exchangeability_500trials"][k]["0.01"]["flow_crc"]["pair_violation_rate"] * 100 for k in um]
    cv = [pb["unsw_qp_zop"]["exchangeability_500trials"][k]["0.01"]["ce_crc"]["pair_violation_rate"] * 100 for k in um]
    xu = np.arange(len(ul))
    b3 = ax2.bar(xu - w / 2, fv, w, color="#c53030", label="Naive Flow-CRC")
    b4 = ax2.bar(xu + w / 2, cv, w, color="#2b6cb0", label="CE-CRC (Theorem 1)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(xu)
    ax2.set_xticklabels(ul)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel(r"Trials Exceeding $\alpha = 0.01$ (%)")
    ax2.set_title("(b) UNSW-NB15-v2 Risk-Violation Rate (500 trials)", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig17_unsw_bipartite_and_shift")
    print("Generated fig15–fig17 in", FIG)


if __name__ == "__main__":
    main()
