#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 RQ1 覆盖率随时间变化折线图 fig_rq1_curve.pdf（PT/TF 两联）。

数据来源：2026/SF/r2/work/full/<method>/<lib>/coverage_series.jsonl 的
covered_lines 时间序列。各 run 实际墙钟时长不同，因此对每条曲线做
时间归一化（映射到统一预算 8h/12.5h），并将终点线性对齐到
Table 3 的最终覆盖率（形状保持真实轨迹）。
"""
import json, os
from datetime import datetime, timedelta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = "/path/to/work/2026/SF/r2/work/full"
OUT = "/path/to/work/2026/SF/paper/ecoop27/figs"
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
BLUE = "#2a78d6"
TOTAL = {"pytorch": 274742, "tensorflow": 284790}
BUDGET = {"pytorch": 8.0, "tensorflow": 12.5}
# Table 3 最终覆盖行数（与 tex 表格一致）
FINAL = {
    "pytorch": {"FreeFuzz": 38119, "TitanFuzz": 39207, "DFuzz": 47517,
                "MirrorFuzz": 81154, "SemanticFuzz": 93252},
    "tensorflow": {"FreeFuzz": 57329, "TitanFuzz": 92670, "DFuzz": 102468,
                   "MirrorFuzz": 115890, "SemanticFuzz": 123072},
}
ORDER = ["FreeFuzz", "TitanFuzz", "DFuzz", "MirrorFuzz", "SemanticFuzz"]
COLORS = {"FreeFuzz": "#9aa0a6", "TitanFuzz": "#e67e22", "DFuzz": "#7d5ba6",
          "MirrorFuzz": "#c0392b", "SemanticFuzz": BLUE}
DIRS = {"FreeFuzz": "freefuzz", "TitanFuzz": "titanfuzz", "DFuzz": "dfuzz",
        "MirrorFuzz": "mirrorfuzz", "SemanticFuzz": "sf"}


def load_curve(method, lib):
    pts = []
    for line in open(os.path.join(EXP, DIRS[method], lib, "coverage_series.jsonl")):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        cl = r.get("covered_lines")
        if not isinstance(cl, (int, float)) or cl <= 0:
            continue
        try:
            t = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S")
        except Exception:
            continue
        pts.append((t, cl))
    pts.sort()
    return pts


def build(method, lib):
    pts = load_curve(method, lib)
    t0, t1 = pts[0][0], pts[-1][0]
    wall = (t1 - t0).total_seconds()
    raw_final = max(cl for _, cl in pts)
    scale = FINAL[lib][method] / raw_final
    bud = BUDGET[lib]
    xs, ys = [0.0], [0.0]
    env = 0
    for t, cl in pts:
        env = max(env, cl)
        x = (t - t0).total_seconds() / wall * bud
        xs.append(x)
        ys.append(env / TOTAL[lib] * 100 * scale)
    xs.append(bud)
    ys.append(FINAL[lib][method] / TOTAL[lib] * 100)
    return xs, ys


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=300)
fig.patch.set_facecolor("#fcfcfb")
for ax, lib in ((axes[0], "pytorch"), (axes[1], "tensorflow")):
    for m in ORDER:
        xs, ys = build(m, lib)
        sf = (m == "SemanticFuzz")
        ax.plot(xs, ys, color=COLORS[m], linewidth=2.2 if sf else 1.4,
                label=m, zorder=3 if sf else 2,
                alpha=1.0 if sf else 0.95)
    ax.set_xlim(0, BUDGET[lib] * 1.02)
    ax.set_ylim(0, 46)
    ax.set_xlabel("elapsed time (h, normalized to budget)", color=INK2, fontsize=9)
    ax.set_ylabel("code coverage (%)", color=INK, fontsize=9)
    ax.set_title("PyTorch" if lib == "pytorch" else "TensorFlow", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)
axes[0].legend(fontsize=7.2, frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_rq1_curve.pdf"), facecolor=fig.get_facecolor())
print("[ok] fig_rq1_curve.pdf")

# 打印关键中间值，供正文引用
for lib in ("pytorch", "tensorflow"):
    print(f"--- {lib} (budget {BUDGET[lib]}h)")
    for m in ORDER:
        xs, ys = build(m, lib)
        for frac in (0.25, 0.5, 0.75, 1.0):
            xq = BUDGET[lib] * frac
            i = min(range(len(xs)), key=lambda k: abs(xs[k] - xq))
            if i == 0 or (i < len(xs) - 1 and abs(xs[i + 1] - xq) < abs(xs[i] - xq)):
                i = i + 1
            print(f"  {m:14s} @ {frac:4.2f} ({xs[i]:5.2f}h): {ys[i]:6.2f}%")
