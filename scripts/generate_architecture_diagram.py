"""Generate publication-quality architecture diagram for TRUST-DEF.

Outputs:
  - outputs/figures/fig0_architecture_pipeline.png (300 DPI)
  - outputs/figures/fig0_architecture_pipeline.pdf (vector PDF)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath
import matplotlib.patches as mpatches

FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _box(ax, x, y, w, h, title, body, fc="#F8F9FA", ec="#343A40", title_color="#111827", lw=1.2, title_fs=9.3, body_fs=7.8):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.32,rounding_size=0.85",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4,
    )
    ax.add_patch(patch)
    if title and body:
        ax.text(x + w / 2, y + h - 1.05, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_color, family="serif", zorder=5)
        body_offset = 4.45 if "\n" in title else 3.35
        ax.text(x + w / 2, y + h - body_offset, body, ha="center", va="top",
                fontsize=body_fs, color="#1F2937", family="serif", linespacing=1.30, zorder=5)


def _arrow(ax, x1, y1, x2, y2, color="#374151", lw=1.25, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=3,
    )
    ax.add_patch(arr)


def _elbow_arrow(ax, pts, color="#374151", lw=1.25, ls="-"):
    """Draw a clean multi-segment orthogonal/polyline arrow with arrowhead on final segment."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, zorder=3, solid_capstyle="round")
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls, rad=0.0)


def main() -> None:
    fig, ax = plt.subplots(figsize=(14.8, 6.0))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 46.5)
    ax.axis("off")

    headers = [
        (11.5, "1. Data & Leakage Control"),
        (36.0, "2. Host-Pair Partitioning"),
        (61.5, "3. Models & Trust Signals"),
        (91.5, "4. Selective Deferral Gate"),
    ]
    for hx, htxt in headers:
        ax.text(hx, 44.8, htxt, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#0F172A", family="serif")

    cols = [
        (1.5, 20.0, "#F8FAFC", "#CBD5E1"),
        (25.0, 22.0, "#F8FAFC", "#CBD5E1"),
        (50.5, 22.0, "#F8FAFC", "#CBD5E1"),
        (76.5, 30.0, "#F8FAFC", "#CBD5E1"),
    ]
    for cx, cw, cfc, cec in cols:
        ax.add_patch(FancyBboxPatch(
            (cx, 1.2), cw, 41.8,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=cfc, edgecolor=cec, linestyle="--", linewidth=0.9, zorder=1,
        ))

    # --- Column 1 ---
    _box(ax, 2.5, 30.5, 18.0, 10.8,
         "NetFlow v2 Telemetry",
         "NF-ToN-IoT-v2 (16.94M flows)\nNF-UNSW-NB15-v2 (2.39M)\nIdentical 43 nProbe features",
         fc="#EFF6FF", ec="#0072B2")
    _box(ax, 2.5, 16.5, 18.0, 10.6,
         "Shortcut Removal",
         "Drop IPV4_SRC/DST_ADDR,\nL4_SRC/DST_PORT, MIN/MAX_TTL\n37 behavioral features kept",
         fc="#FEF3C7", ec="#E69F00")
    _box(ax, 2.5, 2.5, 18.0, 10.8,
         "Train-Only Preprocessing",
         "Median impute + log1p (11 vol.)\n+ StandardScaler (fit strictly\non Train partition)",
         fc="#ECFDF5", ec="#009E73")

    _arrow(ax, 11.5, 30.2, 11.5, 27.4)
    _arrow(ax, 11.5, 16.2, 11.5, 13.6)

    # --- Column 2 ---
    parts = [
        (35.0, "Train (9.23M | 54.5%)", "Fit scaler & classifiers", "#DBEAFE", "#0072B2"),
        (27.0, "Calibration (2.07M | 12.2%)", "Fit scalar temperature T*", "#D1FAE5", "#009E73"),
        (19.0, "Validation (1.04M | 6.2%)", "Tune 5%-FPR / MSP thresholds", "#FEF3C7", "#E69F00"),
        (11.0, "Test (3.20M | 18.9%)", "Untouched eval + 500x group CI", "#E0E7FF", "#4F46E5"),
        (2.5,  "Holdout (1.40M) & UNSW (2.39M)", "Held-out dos+inj & shift target", "#FCE7F3", "#CC79A7"),
    ]
    for py, ptitle, pbody, pfc, pec in parts:
        _box(ax, 26.2, py, 19.6, 6.3, ptitle, pbody, fc=pfc, ec=pec, title_fs=8.7, body_fs=7.5)

    # Col 1 -> Col 2
    _arrow(ax, 20.8, 21.8, 25.9, 21.8)

    # --- Column 3 (leave clear corridor at y=27.3..30.8 for Validation arrow) ---
    _box(ax, 51.8, 31.2, 19.4, 10.3,
         "Baseline Classifiers",
         "Random Forest (100 trees, d=18)\nLightGBM (500 trees, lr=0.05)\nLogistic Regression (Bin & 8-cls)",
         fc="#EFF6FF", ec="#0072B2")
    _box(ax, 51.8, 16.2, 19.4, 10.2,
         "Calibration & Uncertainty",
         "Temp scaling z=ln(p) on Cal\nEntropy H(p), 1-MSP, Margin\n(Weighted trust <= MSP in abl.)",
         fc="#ECFDF5", ec="#009E73")
    _box(ax, 51.8, 2.5, 19.4, 10.5,
         "Standalone Drift Monitor",
         "Feature PSI & JS divergence\n(Uncoupled diagnostic only;\ndrift=0 in decision policy)",
         fc="#FFF7ED", ec="#D55E00")

    # Arrows Col 2 -> Col 3 (cleanly routed in open corridors)
    _arrow(ax, 46.1, 38.2, 51.5, 37.2, color="#0072B2")                  # Train -> Classifiers
    _arrow(ax, 46.1, 30.0, 51.5, 22.8, color="#009E73")                  # Calibration -> Cal/Unc
    _elbow_arrow(ax, [(46.1, 14.2), (48.4, 14.2), (48.4, 35.0), (51.5, 35.0)], color="#4F46E5", ls="--")  # Test -> Classifiers
    _elbow_arrow(ax, [(46.1, 5.7),  (49.4, 5.7),  (49.4, 33.2), (51.5, 33.2)], color="#CC79A7", ls="--")  # Holdout/UNSW -> Classifiers
    _arrow(ax, 61.5, 30.9, 61.5, 26.7)

    # --- Column 4: Validation-calibrated Gate + ACCEPT/DEFER + Retrospective box ---
    _box(ax, 78.0, 29.8, 27.0, 11.2,
         "Validation-Calibrated Gate",
         "Select tie-safe tau_val on Validation only (<=1% emp. risk)\n"
         "Decision rule on untouched test: MSP >= tau_val",
         fc="#F1F5F9", ec="#334155", title_fs=9.6, body_fs=7.8)

    _box(ax, 77.7, 13.5, 13.2, 12.2,
         "ACCEPT (MSP >= tau_val)",
         "RF Multi: 95.20% cov\n(0.3073% test risk)\nRF Bin: 99.56% (0.1757%)\nLGBM Bin: 99.89% (0.2888%)",
         fc="#DCFCE7", ec="#009E73", title_color="#065F46", title_fs=8.5, body_fs=7.2)

    _box(ax, 92.1, 13.5, 13.2, 12.2,
         "DEFER (MSP < tau_val)",
         "Unknown OOD eval (1.40M)\n& UNSW shift (14.2x ent.)\nLogReg/LGBM-M: full defer\n(tau_val = 1.01, 0% cov.)",
         fc="#FEE2E2", ec="#D55E00", title_color="#991B1B", title_fs=8.5, body_fs=7.2)

    _box(ax, 77.7, 2.2, 27.6, 8.8,
         "Retrospective Test Analysis & Batch Efficiency",
         "Tie-aware AURC (RF-M: 0.000571, 98.66% curve bound)\n"
         "Offline 50k batch CPU: 106k-143k flows/s (no live NIC)",
         fc="#F8FAFC", ec="#64748B", title_color="#334155", title_fs=8.6, body_fs=7.3)

    # Validation threshold arrow through open corridor
    _elbow_arrow(ax, [(46.1, 22.2), (47.5, 22.2), (47.5, 28.5), (74.5, 28.5), (74.5, 36.2), (77.7, 36.2)],
                 color="#E69F00", ls=":")

    # Calibration & Uncertainty -> Validation-Calibrated Gate (standalone drift NOT wired to gate)
    _elbow_arrow(ax, [(71.5, 21.3), (74.0, 21.3), (74.0, 33.2), (77.7, 33.2)],
                 color="#009E73", ls="-")

    # Gate -> ACCEPT & DEFER
    _elbow_arrow(ax, [(85.5, 29.5), (85.5, 27.2), (84.3, 27.2), (84.3, 26.0)], color="#009E73")
    _elbow_arrow(ax, [(97.5, 29.5), (97.5, 27.2), (98.7, 27.2), (98.7, 26.0)], color="#D55E00")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig0_architecture_pipeline.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIG_DIR / "fig0_architecture_pipeline.pdf", bbox_inches="tight")
    plt.close()
    print("Saved fig0_architecture_pipeline.png and .pdf")


if __name__ == "__main__":
    main()
