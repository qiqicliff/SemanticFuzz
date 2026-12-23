"""极简纯 Python SVG 折线图（不依赖 matplotlib/numpy）。

环境里的 matplotlib 在 FreeFuzz/numpy 组合下会抛
``ValueError: object __array__ method not producing an array``，但实验需要
"时间-已测样本-coverage" 的可视化；这里直接生成 SVG（浏览器/文档都能打开），
零依赖、确定性输出。
"""

import math

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
          "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def _fmt(v):
    v = float(v)
    if abs(v) >= 1e6:
        return f"{v / 1e6:.2f}M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:.1f}k"
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}"


def line_chart(path, series, title="", xlabel="x", ylabel="y",
               width=760, height=420, logx=False, ymin_zero=True):
    """series: [(label, [(x, y), ...]), ...] -> 写 SVG，返回路径。"""
    series = [(str(lab), [(float(x), float(y)) for x, y in pts])
              for lab, pts in series if pts]
    pts_all = [p for _, pts in series for p in pts]
    if not pts_all:
        return ""
    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = (0.0 if ymin_zero else min(ys)), max(ys)
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1
    ymax *= 1.08

    # 对数 x（样本量跨度大时更好看）
    use_log = logx and xmin > 0 and (xmax / max(xmin, 1e-9)) > 1000
    if use_log:
        lx0, lx1 = math.log10(xmin), math.log10(xmax)
    else:
        lx0, lx1 = xmin, xmax
    if lx1 == lx0:
        lx1 = lx0 + 1

    L, R, T, B = 70, 24, 42, 56
    W, H = width, height
    pw, ph = W - L - R, H - T - B

    def X(x):
        v = math.log10(x) if use_log else x
        return L + (v - lx0) / (lx1 - lx0) * pw

    def Y(y):
        return T + ph - (y - ymin) / (ymax - ymin) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Arial,Helvetica,sans-serif" '
        f'font-size="12">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>',
        f'<text x="{L}" y="22" font-size="15" font-weight="bold">{title}</text>',
    ]
    # 网格 + y 轴刻度
    for i in range(6):
        y = ymin + (ymax - ymin) * i / 5
        py = Y(y)
        out.append(f'<line x1="{L}" y1="{py:.1f}" x2="{L + pw}" '
                   f'y2="{py:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{py + 4:.1f}" text-anchor="end" '
                   f'fill="#555">{_fmt(y)}</text>')
    # x 轴刻度
    for i in range(6):
        if use_log:
            v = lx0 + (lx1 - lx0) * i / 5
            x = 10 ** v
        else:
            x = xmin + (xmax - xmin) * i / 5
        px = X(x if not use_log else x)
        out.append(f'<line x1="{px:.1f}" y1="{T + ph}" x2="{px:.1f}" '
                   f'y2="{T + ph + 4}" stroke="#555" stroke-width="1"/>')
        out.append(f'<text x="{px:.1f}" y="{T + ph + 18}" text-anchor="middle" '
                   f'fill="#555">{_fmt(x)}</text>')
    # 轴
    out.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" '
               f'stroke="#333" stroke-width="1.2"/>')
    out.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" '
               f'y2="{T + ph}" stroke="#333" stroke-width="1.2"/>')
    out.append(f'<text x="{L + pw / 2}" y="{H - 14}" text-anchor="middle">'
               f'{xlabel}{" (log)" if use_log else ""}</text>')
    out.append(f'<text x="16" y="{T + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 16 {T + ph / 2})">{ylabel}</text>')
    # 折线 + 图例
    legend_y = T + 6
    for idx, (label, pts) in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{color}" '
                   f'stroke-width="1.8"/>')
        if len(pts) <= 200:
            for x, y in pts:
                out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.2" '
                           f'fill="{color}"/>')
        out.append(f'<line x1="{L + pw - 170}" y1="{legend_y}" '
                   f'x2="{L + pw - 150}" y2="{legend_y}" stroke="{color}" '
                   f'stroke-width="2.5"/>')
        out.append(f'<text x="{L + pw - 144}" y="{legend_y + 4}" '
                   f'font-size="11">{label[:28]}</text>')
        legend_y += 16
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path
