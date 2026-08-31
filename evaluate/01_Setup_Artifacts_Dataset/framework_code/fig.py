#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic-Unit Combination Distribution — Publication-Ready Boxplot
Clean version without inline annotations.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

# ============ Real data from count.txt ============
pt_full = {'min': 1, 'q1': 1, 'median': 2, 'q3': 6, 'max': 384}
pt_valid = {'min': 0, 'q1': 1, 'median': 2, 'q3': 6, 'max': 384}
tf_full = {'min': 1, 'q1': 2, 'median': 3, 'q3': 12, 'max': 1140}
tf_valid = {'min': 0, 'q1': 2, 'median': 3, 'q3': 12, 'max': 1140}

# ============ Draw one box ============
def draw_box(ax, x, stats, color):
    q1, med, q3 = stats['q1'], stats['median'], stats['q3']
    lo, hi = stats['min'], stats['max']

    rect = Rectangle((x - 0.3, q1), 0.6, q3 - q1,
                     facecolor=color, edgecolor='black', linewidth=0.8, alpha=0.7)
    ax.add_patch(rect)

    ax.plot([x - 0.3, x + 0.3], [med, med], color='black', linewidth=2)

    ax.plot([x, x], [lo, q1], color='black', linewidth=0.8)
    ax.plot([x, x], [q3, hi], color='black', linewidth=0.8)
    ax.plot([x - 0.12, x + 0.12], [lo, lo], color='black', linewidth=0.8)
    ax.plot([x - 0.12, x + 0.12], [hi, hi], color='black', linewidth=0.8)


# ============ Build figure ============
fig, ax = plt.subplots(figsize=(6.5, 4.2))

color_full = '#E74C3C'
color_valid = '#3498DB'

draw_box(ax, 0, pt_full, color_full)
draw_box(ax, 1, pt_valid, color_valid)
draw_box(ax, 3, tf_full, color_full)
draw_box(ax, 4, tf_valid, color_valid)

# ============ Axes formatting ============
ax.set_xlim(-0.5, 5.2)
ax.set_xticks([0.5, 3.5])
ax.set_xticklabels(['PyTorch (n=1,962)', 'TensorFlow (n=4,401)'], fontsize=10)
ax.set_ylabel('Number of Combinations per API', fontsize=11)
ax.set_yscale('symlog', linthresh=1)
ax.set_ylim(0.2, 1800)
ax.grid(axis='y', alpha=0.2, linestyle='--', linewidth=0.5)

# ============ Legend ============
legend_elements = [
    mpatches.Patch(facecolor=color_full, edgecolor='black', alpha=0.7,
                   label='Full Cartesian $|\mathcal{C}_{full}|$'),
    mpatches.Patch(facecolor=color_valid, edgecolor='black', alpha=0.7,
                   label='Valid after Pruning $|\mathcal{U}|$'),
]
ax.legend(handles=legend_elements, loc='upper left',
          bbox_to_anchor=(0.01, 0.99), fontsize=9,
          framealpha=0.9, edgecolor='black', fancybox=False)

# ============ Title ============
ax.set_title('(a) Distribution of Combination Counts per API',
             fontsize=12, fontweight='bold', pad=12)

plt.tight_layout()
plt.savefig('combination_boxplot.pdf', dpi=300, bbox_inches='tight')
plt.savefig('combination_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

print("Figure saved as 'combination_boxplot.pdf' and 'combination_boxplot.png'")