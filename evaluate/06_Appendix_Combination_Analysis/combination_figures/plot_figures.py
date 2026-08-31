#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic-Unit Combination Evaluation — Publication-Ready Figures.

Fig.1 (main text)  : box plot of combination-count distribution (full vs valid)
                      per library — following SemanticFuzz/semantic_unit_combs/fig.py
Fig.2 (appendix)    : log-binned histogram of combination counts (heavy tail)
Fig.3 (appendix)    : mean cardinality of the five semantic units (which drives C)
Fig.4 (appendix)    : pruning effect — |U| vs |C_full| (log-log, y=x reference)
Fig.5 (appendix)    : top-20 APIs by full combination count (richness examples)

Each figure is saved separately as PDF + PNG.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
COMBOS = {
    "pt": os.path.join(SF_ROOT, "evaluate", "unit", "output", "pt_combos.jsonl"),
    "tf": os.path.join(SF_ROOT, "evaluate", "unit", "output", "tf_combos.jsonl"),
}

COLOR_FULL = "#E74C3C"   # red   — theoretical |C_full|
COLOR_VALID = "#3498DB"  # blue  — valid |U| after pruning
COLOR_PT = "#2C3E50"
COLOR_TF = "#16A085"

# ---------------------------------------------------------------------------
# global style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})


def load(lib):
    recs = {}
    with open(COMBOS[lib], encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                recs[d["api_name"]] = d
            except json.JSONDecodeError:
                pass
    return list(recs.values())


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


# ---------------------------------------------------------------------------
# Fig.1 — box plot (main text)
# ---------------------------------------------------------------------------
def draw_box(ax, x, stats, color):
    q1, med, q3 = stats["q1"], stats["median"], stats["q3"]
    lo, hi = stats["min"], stats["max"]
    rect = Rectangle((x - 0.3, q1), 0.6, q3 - q1,
                     facecolor=color, edgecolor="black", linewidth=0.8, alpha=0.7)
    ax.add_patch(rect)
    ax.plot([x - 0.3, x + 0.3], [med, med], color="black", linewidth=2)
    ax.plot([x, x], [lo, q1], color="black", linewidth=0.8)
    ax.plot([x, x], [q3, hi], color="black", linewidth=0.8)
    ax.plot([x - 0.12, x + 0.12], [lo, lo], color="black", linewidth=0.8)
    ax.plot([x - 0.12, x + 0.12], [hi, hi], color="black", linewidth=0.8)


def fig_boxplot():
    def stats(vals):
        a = np.asarray(vals)
        return {"min": a.min(), "q1": np.percentile(a, 25),
                "median": np.percentile(a, 50), "q3": np.percentile(a, 75),
                "max": a.max()}

    pt = load("pt"); tf = load("tf")
    pt_full = stats([r["full_count"] for r in pt])
    pt_valid = stats([r["valid_count"] for r in pt])
    tf_full = stats([r["full_count"] for r in tf])
    tf_valid = stats([r["valid_count"] for r in tf])

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    draw_box(ax, 0, pt_full, COLOR_FULL)
    draw_box(ax, 1, pt_valid, COLOR_VALID)
    draw_box(ax, 3, tf_full, COLOR_FULL)
    draw_box(ax, 4, tf_valid, COLOR_VALID)

    ax.set_xlim(-0.5, 5.2)
    ax.set_xticks([0.5, 3.5])
    # ax.set_xticklabels([f"PyTorch (n={len(pt):,})", f"TensorFlow (n={len(tf):,})"])
    ax.set_xticklabels([f"PyTorch (n=1992)", f"TensorFlow (n=4403)"])
    ax.set_ylabel("Number of Combinations per API")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0.2, 8000)
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.5)

    legend = [
        mpatches.Patch(facecolor=COLOR_FULL, edgecolor="black", alpha=0.7,
                       label=r"Full Cartesian $|{C}_{full}|$"),
        mpatches.Patch(facecolor=COLOR_VALID, edgecolor="black", alpha=0.7,
                       label=r"Valid after Pruning $|{U}|$"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.01, 0.99),
              framealpha=0.9, edgecolor="black", fancybox=False)
    ax.set_title("(a) Distribution of Semantic-Unit Combination Counts per API",
                 fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    save(fig, "fig1_combination_boxplot")
    
    ax.set_title("Distribution of Semantic-Unit Combination Counts per API",
                 fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    save(fig, "fig1_combination_boxplot_single")


# ---------------------------------------------------------------------------
# Fig.2 — log-binned histogram (appendix)
# ---------------------------------------------------------------------------
def fig_histogram():
    full = []
    valid = []
    for lib in ("pt", "tf"):
        for r in load(lib):
            full.append(r["full_count"])
            valid.append(r["valid_count"])

    bins = np.logspace(0, np.log10(8000), 24)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist([full, valid], bins=bins, color=[COLOR_FULL, COLOR_VALID],
            linewidth=1.4,
            label=[r"$|{C}_{full}|$", r"$|{U}|$"], histtype="step")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Combinations per API (log scale)")
    ax.set_ylabel("Number of APIs")
    ax.legend(framealpha=0.9, edgecolor="black", fancybox=False)
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.5)
    ax.set_title("(b) Log-Binned Histogram of Combination Counts (All APIs)",
                 fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig2_histogram")


# ---------------------------------------------------------------------------
# Fig.3 — mean cardinality of the five semantic units (appendix)
# ---------------------------------------------------------------------------
def fig_dimensions():
    dims = {"d": [], "c": [], "p": [], "f": [], "e": []}
    for lib in ("pt", "tf"):
        for r in load(lib):
            c = r["cardinalities"]
            for k in dims:
                dims[k].append(c.get(k, 1))
    labels = [r"$|V_d|$", r"$|V_c|$", r"$|V_p|$", r"$|V_f|$", r"$|V_e|$"]
    means = [float(np.mean(dims[k])) for k in ("d", "c", "p", "f", "e")]
    medians = [float(np.median(dims[k])) for k in ("d", "c", "p", "f", "e")]

    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.bar(x, means, width=0.55, color="#5DADE2", edgecolor="black",
           linewidth=0.8, alpha=0.85)
    ax.bar(x, medians, width=0.55, color="#F4D03F", edgecolor="black",
           linewidth=0.8, alpha=0.6)
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.05, f"{m:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, max(means) * 1.3)
    ax.set_ylabel("Cardinality (mean / median)")
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.5)
    legend = [
        mpatches.Patch(color="#5DADE2", label="Mean"),
        mpatches.Patch(color="#F4D03F", label="Median"),
    ]
    ax.legend(handles=legend, loc="upper left", framealpha=0.9, edgecolor="black", fancybox=False)
    ax.set_title("(c) Mean/Median Cardinality of the Five Semantic Units",
                 fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig3_dimensions")


# ---------------------------------------------------------------------------
# Fig.4 — pruning effect (appendix)
# ---------------------------------------------------------------------------
def fig_pruning():
    full = []
    valid = []
    for lib in ("pt", "tf"):
        for r in load(lib):
            full.append(r["full_count"])
            valid.append(r["valid_count"])
    full = np.asarray(full, dtype=float)
    valid = np.asarray(valid, dtype=float)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.scatter(full, valid, s=8, alpha=0.35, color=COLOR_VALID, edgecolors="none")
    lim = [0.5, 1e4]
    ax.plot(lim, lim, color=COLOR_FULL, linewidth=1.2, linestyle="--",
            label=r"$|{U}| = |{C}_{full}|$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel(r"$|{C}_{full}|$ (log)")
    ax.set_ylabel(r"$|{U}|$ (log)")
    ax.legend(framealpha=0.9, edgecolor="black", fancybox=False)
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    pruned = int((valid < full).sum())
    # ax.set_title(f"(d) Pruning Effect  —  {pruned:,} / {len(full):,} APIs pruned "
    #              "($|{U}| < |{C}_{full}|$)",
    #              fontsize=11, fontweight="bold", pad=10)
    ax.set_title(f"(d) Pruning Effect  —  {pruned:,} / 6395 APIs pruned "
                 "($|{U}| < |{C}_{full}|$)",
                 fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig4_pruning")


# ---------------------------------------------------------------------------
# Fig.5 — top-20 APIs (appendix)
# ---------------------------------------------------------------------------
def fig_topk():
    recs = load("pt") + load("tf")
    recs = sorted(recs, key=lambda r: -r["full_count"])[:20]
    names = [r["api_name"].split(".")[-1] if len(r["api_name"].split(".")[-1]) <= 22
             else r["api_name"].split(".")[-1][:20] + "..." for r in recs]
    full = [r["full_count"] for r in recs]
    valid = [r["valid_count"] for r in recs]

    y = np.arange(len(recs))[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.barh(y + 0.2, full, height=0.4, color=COLOR_FULL, edgecolor="black",
            linewidth=0.5, alpha=0.8, label=r"$|{C}_{full}|$")
    ax.barh(y - 0.2, valid, height=0.4, color=COLOR_VALID, edgecolor="black",
            linewidth=0.5, alpha=0.8, label=r"$|{U}|$")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Combinations (log scale)")
    ax.legend(framealpha=0.9, edgecolor="black", fancybox=False, loc="lower right")
    ax.grid(axis="x", alpha=0.2, linestyle="--", linewidth=0.5)
    ax.set_title("(e) Top-20 APIs by Full Combination Count", fontsize=11,
                 fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig5_topk")


if __name__ == "__main__":
    print("Generating figures ...")
    fig_boxplot()
    fig_histogram()
    fig_dimensions()
    fig_pruning()
    fig_topk()
    print("Done.")
