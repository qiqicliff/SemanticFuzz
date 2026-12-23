#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 ECOOP 新评估章节图：
   fig_rq2_combos.pdf   三库 |C_full| vs |U| 箱线图（log 刻度，红=full 蓝=valid，沿用原文配色）
   fig_rq1_coverage.pdf RQ1 覆盖率对比柱状图（PT/TF 两联）
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogitLocator

EXP = "/path/to/work/2026/exp/runs_full"
OUT = "/path/to/work/2026/SF/paper/ecoop27/figs"
os.makedirs(OUT, exist_ok=True)

# 配色：沿用原文 boxplot 的 红=C_full / 蓝=U
RED, RED_TINT, RED_DARK = "#c0392b", "#f6d7d2", "#7b241c"
BLUE, BLUE_TINT, BLUE_DARK = "#2a78d6", "#cde2fb", "#104281"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

def load(lib):
    full, valid = [], []
    for l in open(os.path.join(EXP, lib, "combos.jsonl")):
        l = l.strip()
        if not l:
            continue
        try:
            r = json.loads(l)
        except Exception:
            continue
        fc, vc = r.get("full_count"), r.get("valid_count")
        if isinstance(fc, (int, float)) and isinstance(vc, (int, float)):
            full.append(max(fc, 0.3162))   # log 刻度下 0 -> ~0.56
            valid.append(max(vc, 0.3162))
    return full, valid

libs = ["pytorch", "tensorflow", "oneflow"]
names = ["PyTorch", "TensorFlow", "OneFlow"]
data = {n: load(p) for n, p in zip(names, libs)}

# ---------- 图 1: 组合数量分布箱线图（1x2 两联：|C_full| 与 |U|）----------
from matplotlib.patches import Patch
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), dpi=300)
fig.patch.set_facecolor("#fcfcfb")
for ax, key, c, tint, dark, label in (
    (axes[0], "full", RED, RED_TINT, RED_DARK, r"$|C_{\mathrm{full}}|$ per API"),
    (axes[1], "valid", BLUE, BLUE_TINT, BLUE_DARK, r"$|U|$ per API (after pruning)"),
):
    d = [data[n][0 if key == "full" else 1] for n in names]
    ax.boxplot(d, tick_labels=names, showfliers=True, patch_artist=True,
               boxprops=dict(facecolor=tint, edgecolor=c, linewidth=1.2),
               whiskerprops=dict(color=c, linewidth=1.2),
               capprops=dict(color=c, linewidth=1.2),
               medianprops=dict(color=dark, linewidth=1.8),
               flierprops=dict(marker="o", markersize=2.0, alpha=0.35,
                                markerfacecolor=INK2, markeredgecolor="none"))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=[1, 10], numticks=8))
    ax.set_ylabel(label, color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)
    labs = [f"{n}\n(n={len(d[i])})" for i, n in enumerate(names)]
    ax.set_xticks(range(1, 4), labs, fontsize=8.5)
    patch = Patch(facecolor=tint, edgecolor=c, linewidth=1.2, label=key)
    ax.legend(handles=[patch], loc="upper right", frameon=False, fontsize=8.5,
              handlelength=1.4, handleheight=0.8)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_rq2_combos.pdf"), facecolor=fig.get_facecolor())
plt.close(fig)
print("[ok] fig_rq2_combos.pdf")

# ---------- 图 2: RQ1 覆盖率对比柱状图 ----------
PT, TF = 274742, 284790
base = [("FreeFuzz", 38119, 57329), ("TitanFuzz", 39207, 92670),
        ("DFuzz", 47517, 102468), ("MirrorFuzz", 81154, 115890),
        ("SemanticFuzz", 93252, 123072)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=300)
fig.patch.set_facecolor("#fcfcfb")
for ax, den, lib in ((axes[0], PT, "PyTorch"), (axes[1], TF, "TensorFlow")):
    vals = [b[1] if lib == "PyTorch" else b[2] for b in base]
    vals = [v / den * 100 for v in vals]
    cols = ["#9aa0a6"] * 4 + [BLUE]
    bars = ax.bar(range(len(base)), vals, color=cols, edgecolor=INK2, linewidth=0.5,
                  width=0.62)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{vals[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(base)))
    ax.set_xticklabels([b[0] for b in base], rotation=18, ha="right", fontsize=7.8)
    ax.set_ylabel("code coverage (%)", color=INK, fontsize=9)
    ax.set_title(lib, fontsize=10, color=INK)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_rq1_coverage.pdf"), facecolor=fig.get_facecolor())
plt.close(fig)
print("[ok] fig_rq1_coverage.pdf")
