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
         "Temperature Scaling",
         "Pseudo-logits z = ln(p)\nBounded scalar NLL fit (T*)\nMulticlass RF ECE: 1.57->0.91%",
         fc="#ECFDF5", ec="#009E73")
    _box(ax, 51.8, 2.5, 19.4, 10.5,
         "Uncertainty & Drift Signals",
         "Entropy H(p), 1-MSP, Margin\n+ Covariate PSI / JS drift\n(Weighted trust <= MSP in abl.)",
         fc="#FFF7ED", ec="#D55E00")

    # Arrows Col 2 -> Col 3 (cleanly routed in open corridors)
    _arrow(ax, 46.1, 38.2, 51.5, 37.2, color="#0072B2")                  # Train -> Classifiers
    _arrow(ax, 46.1, 30.0, 51.5, 22.8, color="#009E73")                  # Calibration -> Temp Scaling
    _elbow_arrow(ax, [(46.1, 14.2), (48.4, 14.2), (48.4, 35.0), (51.5, 35.0)], color="#4F46E5", ls="--")  # Test -> Classifiers
    _elbow_arrow(ax, [(46.1, 5.7),  (49.4, 5.7),  (49.4, 33.2), (51.5, 33.2)], color="#CC79A7", ls="--")  # Holdout/UNSW -> Classifiers
    _arrow(ax, 61.5, 30.9, 61.5, 26.7)
    _arrow(ax, 61.5, 15.9, 61.5, 13.3)

    # --- Column 4: Gate on top, ACCEPT and DEFER side-by-side below ---
    _box(ax, 78.5, 26.8, 26.0, 12.2,
         "Selective Decision Gate",
         "Accept if confidence >= tau  |  Defer if uncertainty > tau\n"
         "(tau tuned on Validation split; PSI monitors covariate shift)",
         fc="#F1F5F9", ec="#334155", title_fs=9.8, body_fs=8.0)

    _box(ax, 77.7, 2.8, 13.0, 15.0,
         "ACCEPT\n(Automated)",
         "RF Multi:\n98.66% @ <=1% risk\n0.0092% err @ 80% cov\n\nWindows E2E:\n106k-143k flows/s",
         fc="#DCFCE7", ec="#009E73", title_color="#065F46", title_fs=9.0, body_fs=7.5)

    _box(ax, 92.3, 2.8, 13.2, 15.0,
         "DEFER\n(Analyst / Alert)",
         "98.3% errors caught\nin top 5% (RF Bin)\n\nUNSW: 14.2x entropy\n(78.1% deferred)\nInj 44.5% vs DoS 13.2%",
         fc="#FEE2E2", ec="#D55E00", title_color="#991B1B", title_fs=9.0, body_fs=7.5)

    # Validation threshold arrow through open corridor y=28.8 above Temperature Scaling
    _elbow_arrow(ax, [(46.1, 22.2), (47.5, 22.2), (47.5, 28.8), (74.5, 28.8), (74.5, 33.8), (78.2, 33.8)],
                 color="#E69F00", ls=":")

    # Uncertainty signals -> Selective Gate (clean right-corridor elbow)
    _elbow_arrow(ax, [(71.5, 7.8), (74.0, 7.8), (74.0, 31.2), (78.2, 31.2)],
                 color="#D55E00", ls="-")

    # Gate -> ACCEPT & DEFER (clean downward branches, zero crossing)
    _elbow_arrow(ax, [(86.0, 26.5), (86.0, 22.2), (84.2, 22.2), (84.2, 18.1)], color="#009E73")
    _elbow_arrow(ax, [(97.0, 26.5), (97.0, 22.2), (98.9, 22.2), (98.9, 18.1)], color="#D55E00")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig0_architecture_pipeline.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIG_DIR / "fig0_architecture_pipeline.pdf", bbox_inches="tight")
    plt.close()
    print("Saved fig0_architecture_pipeline.png and .pdf")


if __name__ == "__main__":
    main()
