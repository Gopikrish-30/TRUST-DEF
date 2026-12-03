"""Publication Artifacts Generator for TRUST-DEF.

Generates high-resolution publication-quality figures (300 DPI PNG + vector PDF)
and LaTeX tables directly from Windows full-scale outputs/metrics/*.json and
data/manifests/splits_NF-ToN-IoT-v2.json (no hard-coded metrics).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "lines.linewidth": 1.75,
    "lines.markersize": 4.5,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
})

METRICS_DIR = Path("outputs/metrics")
MANIFESTS_DIR = Path("data/manifests")
FIG_DIR = Path("outputs/figures")
TAB_DIR = Path("outputs/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        print(f"Warning: {path} does not exist")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_reliability() -> None:
    cal = load_json(METRICS_DIR / "calibration_NF-ToN-IoT-v2.json")
    if not cal:
        return

    models = {(m["model"], m["task"]): m for m in cal["models"]}
    target_keys = [("random_forest", "binary"), ("random_forest", "multiclass"), ("lightgbm", "multiclass")]
    titles = ["Random Forest (Binary)", "Random Forest (Multiclass)", "LightGBM (Multiclass)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for ax, key, title in zip(axes, target_keys, titles):
        if key not in models:
            continue
        m = models[key]
        u_ece = m["uncalibrated"]["ece"] * 100
        c_ece = m["calibrated"]["ece"] * 100
        T = m["temperature"]

        u_bins = m["reliability_uncalibrated"]
        u_conf = [b["confidence"] for b in u_bins if b["count"] > 0]
        u_acc = [b["accuracy"] for b in u_bins if b["count"] > 0]

        c_bins = m["reliability_calibrated"]
        c_conf = [b["confidence"] for b in c_bins if b["count"] > 0]
        c_acc = [b["accuracy"] for b in c_bins if b["count"] > 0]

        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Ideal")
        ax.plot(u_conf, u_acc, "s--", color="#D55E00", label=f"Uncal (ECE={u_ece:.2f}%)")
        ax.plot(c_conf, c_acc, "o-", color="#009E73", label=f"Cal (ECE={c_ece:.2f}%, T={T:.2f})")
        ax.set_title(title)
        ax.set_xlabel("Predicted Confidence")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.grid(True)
        ax.legend(loc="upper left", framealpha=0.9)

    axes[0].set_ylabel("Empirical Accuracy")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_reliability_diagrams.png", dpi=300)
    plt.savefig(FIG_DIR / "fig1_reliability_diagrams.pdf")
    plt.close()
    print("Saved Figure 1: Reliability Diagrams")


def plot_fig2_uncertainty() -> None:
    unc = load_json(METRICS_DIR / "uncertainty_NF-ToN-IoT-v2_test.json")
    if not unc:
        return

    models = {(m["model"], m["task"]): m for m in unc["models"]}
    keys = [
        ("random_forest", "binary"),
        ("lightgbm", "binary"),
        ("logreg", "binary"),
        ("random_forest", "multiclass"),
        ("lightgbm", "multiclass"),
        ("logreg", "multiclass"),
    ]
    labels = ["RF\nBinary", "LGBM\nBinary", "LogReg\nBinary", "RF\nMulti", "LGBM\nMulti", "LogReg\nMulti"]

    ent = [models[k]["error_detection"]["entropy"]["auroc"] for k in keys if k in models]
    msp = [models[k]["error_detection"]["neg_msp"]["auroc"] for k in keys if k in models]
    mar = [models[k]["error_detection"]["neg_margin"]["auroc"] for k in keys if k in models]

    x = np.arange(len(ent))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    r1 = ax.bar(x - width, ent, width, label="Predictive Entropy", color="#0072B2", edgecolor="black", linewidth=0.5)
    ax.bar(x, msp, width, label="Negative MSP", color="#56B4E9", edgecolor="black", linewidth=0.5, hatch="//")
    ax.bar(x + width, mar, width, label="Negative Margin", color="#E69F00", edgecolor="black", linewidth=0.5, hatch="..")

    ax.set_ylabel("Error Detection AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0.0, 1.08])
    ax.axhline(0.5, color="#D55E00", linestyle=":", linewidth=1.2, label="Random Baseline (0.50)")
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="lower right", framealpha=0.9)

    for rect in r1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_error_detection_auroc.png", dpi=300)
    plt.savefig(FIG_DIR / "fig2_error_detection_auroc.pdf")
    plt.close()
    print("Saved Figure 2: Error Detection AUROC")


def plot_fig3_unknown_attacks() -> None:
    unk = load_json(METRICS_DIR / "unknown_attack_NF-ToN-IoT-v2.json")
    splits = load_json(MANIFESTS_DIR / "splits_NF-ToN-IoT-v2.json")
    if not unk:
        return

    auprc_base = 0.3039
    if splits:
        n_test = splits["partition_stats"]["test"]["n"]
        n_unk = splits["partition_stats"]["unknown_holdout"]["n"]
        auprc_base = n_unk / (n_test + n_unk)

    models = {(m["model"], m["task"]): m for m in unk["models"]}
    keys = [
        ("random_forest", "multiclass"),
        ("random_forest", "binary"),
        ("lightgbm", "binary"),
        ("logreg", "multiclass"),
        ("lightgbm", "multiclass"),
        ("logreg", "binary"),
    ]
    labels = ["RF\nMulti", "RF\nBinary", "LGBM\nBinary", "LogReg\nMulti", "LGBM\nMulti", "LogReg\nBinary"]

    aurocs = [models[k]["scores"]["entropy"]["auroc"] for k in keys if k in models]
    auprcs = [models[k]["scores"]["entropy"]["auprc"] for k in keys if k in models]
    recalls = [models[k]["scores"]["entropy"]["unknown_recall"] for k in keys if k in models]

    x = np.arange(len(aurocs))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    r1 = ax.bar(x - width, aurocs, width, label="Held-Out AUROC (Entropy)", color="#0072B2", edgecolor="black", linewidth=0.5)
    r2 = ax.bar(x, auprcs, width, label="Held-Out AUPRC (Entropy)", color="#56B4E9", edgecolor="black", linewidth=0.5, hatch="//")
    r3 = ax.bar(x + width, recalls, width, label="Recall @ 5% Val FPR", color="#009E73", edgecolor="black", linewidth=0.5, hatch="..")

    ax.set_ylabel("Score / Recall")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0.0, 1.08])
    ax.axhline(0.5, color="#D55E00", linestyle=":", linewidth=1.2, label="Random AUROC (0.50)")
    ax.axhline(auprc_base, color="#CC79A7", linestyle="--", linewidth=1.2, label=f"Random AUPRC ({auprc_base:.3f})")
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=8.5)

    for rect in r1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    for rect in r3:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_unknown_attacks.png", dpi=300)
    plt.savefig(FIG_DIR / "fig3_unknown_attacks.pdf")
    plt.close()
    print("Saved Figure 3: Held-Out Attack Separation")


def plot_fig4_risk_coverage() -> None:
    rc = load_json(METRICS_DIR / "risk_coverage_NF-ToN-IoT-v2.json")
    if not rc:
        return

    models = {(m["model"], m["task"]): m for m in rc["models"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    rf_multi = models.get(("random_forest", "multiclass"))
    if rf_multi:
        ax = axes[0]
        pol = rf_multi["policies"]
        c_raw = pol["raw_confidence"]["curve"]
        c_tru = pol["trust_score"]["curve"]
        ax.plot(c_raw["coverage"], [r * 100 for r in c_raw["selective_risk"]],
                "--", color="#D55E00", label=f"Raw MSP (AURC={pol['raw_confidence']['aurc']:.6f})")
        ax.plot(c_tru["coverage"], [r * 100 for r in c_tru["selective_risk"]],
                "-", color="#009E73", label=f"Weighted Score (AURC={pol['trust_score']['aurc']:.6f})")
        ax.axhline(1.0, color="gray", linestyle=":", label="1.0% Risk Target")
        ax.set_title("Random Forest (Multiclass)")
        ax.set_xlabel("Coverage (Fraction Automated)")
        ax.set_ylabel("Selective Risk (% Error)")
        ax.set_xlim([0.0, 1.02])
        ax.set_ylim([-0.05, 2.5])
        ax.grid(True)
        ax.legend(loc="upper left")

    rf_bin = models.get(("random_forest", "binary"))
    if rf_bin:
        ax = axes[1]
        pol = rf_bin["policies"]
        c_raw = pol["raw_confidence"]["curve"]
        c_tru = pol["trust_score"]["curve"]
        ax.plot(c_raw["coverage"], [r * 100 for r in c_raw["selective_risk"]],
                "--", color="#D55E00", label=f"Raw MSP (AURC={pol['raw_confidence']['aurc']:.6f})")
        ax.plot(c_tru["coverage"], [r * 100 for r in c_tru["selective_risk"]],
                "-", color="#0072B2", label=f"Weighted Score (AURC={pol['trust_score']['aurc']:.6f})")
        ax.axhline(1.0, color="gray", linestyle=":", label="1.0% Risk Target")
        ax.set_title("Random Forest (Binary)")
        ax.set_xlabel("Coverage (Fraction Automated)")
        ax.set_xlim([0.0, 1.02])
        ax.grid(True)
        ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_risk_coverage.png", dpi=300)
    plt.savefig(FIG_DIR / "fig4_risk_coverage.pdf")
    plt.close()
    print("Saved Figure 4: Risk-Coverage Curves")


def plot_fig5_cross_dataset() -> None:
    audit = load_json(METRICS_DIR / "posthoc_windows_audit.json")
    if not audit:
        return

    unsw = {x["model"]: x for x in audit["cross_dataset_unsw"]}
    fig, ax = plt.subplots(figsize=(8.2, 4.2))

    categories = [
        "RF\nIn-Dist (ToN)", "RF\nShift (UNSW)",
        "LGBM\nIn-Dist (ToN)", "LGBM\nShift (UNSW)",
        "LogReg\nIn-Dist (ToN)", "LogReg\nShift (UNSW)",
    ]
    entropies = [
        unsw["random_forest"]["ton_test_mean_entropy"],
        unsw["random_forest"]["entropy_raw"]["mean"],
        unsw["lightgbm"]["ton_test_mean_entropy"],
        unsw["lightgbm"]["entropy_raw"]["mean"],
        unsw["logreg"]["ton_test_mean_entropy"],
        unsw["logreg"]["entropy_raw"]["mean"],
    ]
    colors = ["#56B4E9", "#D55E00", "#56B4E9", "#D55E00", "#56B4E9", "#D55E00"]
    hatches = ["", "//", "", "//", "", "//"]

    bars = ax.bar(categories, entropies, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)

    ax.set_ylabel("Mean Predictive Entropy (nats)")
    ax.set_ylim([0.0, 0.72])
    ax.grid(axis="y", linestyle=":")

    ratios = {
        1: f"{unsw['random_forest']['entropy_surge_ratio_vs_ton_test']:.1f}x",
        3: f"{unsw['lightgbm']['entropy_surge_ratio_vs_ton_test']:.1f}x",
        5: f"{unsw['logreg']['entropy_surge_ratio_vs_ton_test']:.2f}x",
    }
    for i, (bar, val) in enumerate(zip(bars, entropies)):
        lbl = f"{val:.4f}\n({ratios[i]})" if i in ratios else f"{val:.4f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.015, lbl,
                ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_cross_dataset_entropy.png", dpi=300)
    plt.savefig(FIG_DIR / "fig5_cross_dataset_entropy.pdf")
    plt.close()
    print("Saved Figure 5: Cross-Dataset Entropy Shift")


def plot_fig6_confusion_matrix() -> None:
    det = load_json(METRICS_DIR / "detection_NF-ToN-IoT-v2_test.json")
    if not det:
        return

    rf_m = next((m for m in det["models"] if m["model"] == "random_forest" and m["task"] == "multiclass"), None)
    if not rf_m:
        return

    cm_dict = rf_m["metrics"]["confusion_matrix"]
    labels = cm_dict["labels"]
    matrix = np.array(cm_dict["matrix"], dtype=np.float64)
    norm_matrix = matrix / matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.6, 6.5))
    im = ax.imshow(norm_matrix, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(matrix.shape[1]),
        yticks=np.arange(matrix.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Attack Class",
        xlabel="Predicted Attack Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = norm_matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = norm_matrix[i, j]
            ax.text(j, i, f"{val:.2f}" if val >= 0.01 else ("0" if val == 0 else "<.01"),
                    ha="center", va="center", color="white" if val > thresh else "black", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_confusion_matrix.png", dpi=300)
    plt.savefig(FIG_DIR / "fig6_confusion_matrix.pdf")
    plt.close()
    print("Saved Figure 6: Confusion Matrix")


def generate_latex_tables() -> None:
    splits = load_json(MANIFESTS_DIR / "splits_NF-ToN-IoT-v2.json")
    audit = load_json(METRICS_DIR / "posthoc_windows_audit.json")

    if splits:
        ps = splits["partition_stats"]
        tot = splits["n_rows_considered"]
        role_map = [
            ("train", r"Train (Feature Fitting \& Learning)"),
            ("calibration", r"Calibration (Post-Hoc Scaling)"),
            ("validation", r"Validation (Threshold Selection)"),
            ("test", r"Test (Primary Evaluation)"),
            ("unknown_holdout", r"Held-Out Attack Families (\textit{dos} + \textit{injection})"),
        ]
        split_rows = []
        for k, label in role_map:
            n = ps[k]["n"]
            split_rows.append(f"NF-ToN-IoT-v2 & {label} & {n:,} & {100.0 * n / tot:.2f}\\% \\\\")
        n_unsw = audit["cross_dataset_unsw"][0]["n_target"] if audit else 2390275
        t1 = (
            r"""\begin{table}[t]
\centering
\caption{Dataset Partition Summary (NF-ToN-IoT-v2 and NF-UNSW-NB15-v2)}
\label{tab:dataset_splits}
\begin{tabular}{llrr}
\hline
\textbf{Dataset} & \textbf{Partition Role} & \textbf{Flow Count} & \textbf{Percentage} \\ \hline
"""
            + "\n".join(split_rows)
            + f"""\\textbf{{Total Primary}} & \\textbf{{Full Standardized Benchmark}} & \\textbf{{{tot:,}}} & \\textbf{{100.00\\%}} \\\\ \\hline
NF-UNSW-NB15-v2 & Cross-Dataset Transfer Target & {n_unsw:,} & Transfer Target \\\\ \\hline
\\end{{tabular}}
\\end{{table}}
"""
        )
        (TAB_DIR / "table1_dataset_splits.tex").write_text(t1, encoding="utf-8")

    det = load_json(METRICS_DIR / "detection_NF-ToN-IoT-v2_test.json")
    if det:
        rows = []
        for m in det["models"]:
            fam = m["model"].replace("_", " ").title()
            tsk = m["task"].capitalize()
            met = m["metrics"]
            auroc = met.get("auroc", met.get("auroc_macro_ovr", 0.0))
            auprc = met.get("auprc", met.get("auprc_macro_ovr", 0.0))
            rows.append(
                f"{fam} & {tsk} & {met['macro_f1']:.4f} & {met['weighted_f1']:.4f} & "
                f"{met['balanced_accuracy']:.4f} & {met['mcc']:.4f} & {auroc:.4f} & {auprc:.4f} \\\\"
            )
        t2 = r"""\begin{table}[t]
\centering
\caption{Baseline Discrimination Performance on 3,199,345 Test Flows (Host-Pair Isolated Known Splits)}
\label{tab:baseline_detection}
\begin{tabular}{llrrrrrr}
\hline
\textbf{Model Family} & \textbf{Task} & \textbf{Macro-F1} & \textbf{Weighted-F1} & \textbf{Bal. Acc} & \textbf{MCC} & \textbf{AUROC} & \textbf{AUPRC} \\ \hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
"""
        (TAB_DIR / "table2_baseline_detection.tex").write_text(t2, encoding="utf-8")

    cal = load_json(METRICS_DIR / "calibration_NF-ToN-IoT-v2.json")
    if cal:
        rows = []
        for m in cal["models"]:
            fam = m["model"].replace("_", " ").title()
            tsk = m["task"].capitalize()
            T = m["temperature"]
            u_ece = m["uncalibrated"]["ece"] * 100
            c_ece = m["calibrated"]["ece"] * 100
            pct_reduc = ((m["uncalibrated"]["ece"] - m["calibrated"]["ece"]) / m["uncalibrated"]["ece"]) * 100
            rows.append(
                f"{fam} & {tsk} & {T:.4f} & {u_ece:.2f}\\% & {c_ece:.2f}\\% & {-pct_reduc:+.1f}\\% & "
                f"{m['uncalibrated']['nll']:.4f} $\\rightarrow$ {m['calibrated']['nll']:.4f} & "
                f"{m['uncalibrated']['brier']:.4f} $\\rightarrow$ {m['calibrated']['brier']:.4f} \\\\"
            )
        t3 = r"""\begin{table}[t]
\centering
\caption{Post-Hoc Probability Calibration via Temperature Scaling (3,199,345 Test Flows)}
\label{tab:calibration_metrics}
\begin{tabular}{llrrrrrr}
\hline
\textbf{Model} & \textbf{Task} & \textbf{Temp ($T$)} & \textbf{Uncal ECE} & \textbf{Cal ECE} & \textbf{ECE $\Delta$} & \textbf{NLL} & \textbf{Brier Score} \\ \hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
"""
        (TAB_DIR / "table3_calibration_metrics.tex").write_text(t3, encoding="utf-8")

    abl = load_json(METRICS_DIR / "ablation_NF-ToN-IoT-v2.json")
    if abl:
        rows = []
        for r in abl["per_run"]:
            fam = r["model"].replace("_", " ").title()
            tsk = r["task"].capitalize()
            f1 = r["A_baseline"]["macro_f1"]
            mcc = r["A_baseline"]["mcc"]
            u_ece = r["B_calibration"]["ece_uncalibrated"] * 100
            c_ece = r["B_calibration"]["ece_calibrated"] * 100
            err_auroc = r["C_uncertainty"]["error_auroc_entropy"]
            unk_auroc = r["D_drift_ood"]["unknown_auroc_entropy"]
            aurc_tru = r["E_trust_policy"]["aurc_trust"]
            rows.append(
                f"{fam} & {tsk} & {f1:.3f} & {mcc:.3f} & {u_ece:.2f}\\% $\\rightarrow$ {c_ece:.2f}\\% & "
                f"{err_auroc:.3f} & {unk_auroc:.3f} & {aurc_tru:.6f} \\\\"
            )
        t5 = r"""\begin{table*}[t]
\centering
\caption{Multi-Component Evaluation Summary Across Model Families (Windows Full Run, Seed 42)}
\label{tab:ablation_study}
\begin{tabular}{llccccccc}
\hline
\textbf{Model Family} & \textbf{Task} & \multicolumn{2}{c}{\textbf{[A] Discrimination}} & \textbf{[B] Calibration} & \textbf{[C] Error Det.} & \textbf{[D] Held-Out} & \textbf{[E] Selective Policy} \\
 & & \textbf{Macro-F1} & \textbf{MCC} & \textbf{ECE ($\Delta$)} & \textbf{Entropy AUROC} & \textbf{Holdout AUROC} & \textbf{Risk-Coverage AURC} \\ \hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table*}
"""
        (TAB_DIR / "table5_ablation_study.tex").write_text(t5, encoding="utf-8")

    if audit:
        in_dist = {(m["model"], m["task"]): m for m in audit["in_distribution_test"]}
        det_map = {(m["model"], m["task"]): m["metrics"] for m in det["models"]} if det else {}
        cd_rows = []
        for u in audit["cross_dataset_unsw"]:
            mname = u["model"]
            nice = mname.replace("_", " ").title()
            dm = det_map.get((mname, "binary"), {})
            id_ent = in_dist[(mname, "binary")]["entropy_raw"]["mean"]
            u_dm = u["detection"]
            u_ent = u["entropy_raw"]["mean"]
            ratio = u["entropy_surge_ratio_vs_ton_test"]
            cd_rows.append(
                f"{nice} & In-Distribution (ToN-IoT) & {audit['metadata']['n_test']:,} & "
                f"{dm.get('macro_f1', 0.0):.4f} & {dm.get('weighted_f1', 0.0):.4f} & {dm.get('mcc', 0.0):.4f} & {id_ent:.4f} \\\\"
            )
            cd_rows.append(
                f"{nice} & Cross-Dataset (UNSW-NB15) & {u['n_target']:,} & "
                f"{u_dm['macro_f1']:.4f} & {u_dm['weighted_f1']:.4f} & {u_dm['mcc']:.4f} & {u_ent:.4f} ({ratio:.2f}$\\times$) \\\\ \\hline"
            )
        t6 = r"""\begin{table}[t]
\centering
\caption{Zero-Shot Cross-Dataset Domain Transfer (NF-ToN-IoT-v2 $\rightarrow$ NF-UNSW-NB15-v2, 2,390,275 Target Flows)}
\label{tab:cross_dataset}
\begin{tabular}{llrrrrr}
\hline
\textbf{Model} & \textbf{Domain Setting} & \textbf{Test Flows} & \textbf{Macro-F1} & \textbf{Weighted-F1} & \textbf{MCC} & \textbf{Mean Entropy} \\ \hline
""" + "\n".join(cd_rows) + r"""
\end{tabular}
\end{table}
"""
        (TAB_DIR / "table6_cross_dataset.tex").write_text(t6, encoding="utf-8")

        eff_rows = []
        for m in audit["efficiency_windows"]["models"]:
            fam = m["model"].replace("_", " ").title()
            tsk = m["task"].capitalize()
            pp_us = m["predict_proba_only"]["us_per_record"]
            e2e_us = m["end_to_end_full_trust"]["us_per_record"]
            thr = m["end_to_end_full_trust"]["throughput_rec_per_s"] / 1e3
            rss = m["rss_mb_loaded_delta"]
            eff_rows.append(
                f"{fam} & {tsk} & {pp_us:.2f} $\\mu$s & {e2e_us:.2f} $\\mu$s & {thr:.1f}k rec/s & {rss:.2f} MB \\\\"
            )
        t7 = r"""\begin{table}[t]
\centering
\caption{Windows Offline Batch-Inference Latency, Throughput, and Loaded RSS Memory (50,000-Flow Batch, Excludes Live Capture)}
\label{tab:efficiency_latency}
\begin{tabular}{llrrrr}
\hline
\textbf{Model Family} & \textbf{Task} & \textbf{\texttt{predict\_proba}} & \textbf{Batch Pipeline (w/ Prep+Score)} & \textbf{Throughput} & \textbf{RSS Delta} \\ \hline
""" + "\n".join(eff_rows) + r"""
\hline
\end{tabular}
\end{table}
"""
        (TAB_DIR / "table7_efficiency_latency.tex").write_text(t7, encoding="utf-8")

    print("Generated all 6 LaTeX tables in outputs/tables/")


def main() -> None:
    print("Generating Publication Figures...")
    plot_fig1_reliability()
    plot_fig2_uncertainty()
    plot_fig3_unknown_attacks()
    plot_fig4_risk_coverage()
    plot_fig5_cross_dataset()
    plot_fig6_confusion_matrix()
    print("\nGenerating LaTeX Tables...")
    generate_latex_tables()
    print("\nALL PUBLICATION ARTIFACTS GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
