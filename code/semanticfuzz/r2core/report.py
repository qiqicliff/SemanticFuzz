"""对比实验汇总：扫描各腿 result.json -> comparison.json / .md / .csv。

指标口径（与 base.md 一致）：
  * API 覆盖（严）：至少 1 个程序运行成功（无未捕获异常）的 API 数；
  * API 覆盖（宽）：至少 1 个程序可执行（success 或 Python 异常）的 API 数；
  * 代码覆盖率：coverage.py 对目标库包的行覆盖（covered_lines / stmts）；
  * token：统一 Qwen3-80b 后端调用量（prompt + completion）；TitanFuzz 用
    本地 incoder-1B、FreeFuzz 无 LLM -> N/A；
  * 运行时间：生成阶段墙钟、覆盖率回放墙钟、实验腿总墙钟。
"""

import csv
import glob
import json
import os

from . import config
from .util import fmt_secs, load_json, now_str, save_json

METHOD_ORDER = ["SF", "SF-NoBoundary", "SF-NoRecombine", "TitanFuzz",
                "FreeFuzz", "DFuzz", "MirrorFuzz", "SF-Combos"]
LIB_ORDER = ["pytorch", "tensorflow", "oneflow"]


def scan(work_root=None):
    work_root = work_root or config.WORK_ROOT
    rows = {}
    for p in glob.glob(os.path.join(work_root, "**", "result.json"),
                       recursive=True):
        d = load_json(p)
        if not isinstance(d, dict) or "method" not in d or "lib" not in d:
            continue
        if "coverage" not in d and "combos" not in d:
            continue
        key = (d.get("method"), d.get("lib"), d.get("tag") or "")
        old = rows.get(key)
        if old is None or str(d.get("finished", "")) >= str(old.get("finished", "")):
            d["_path"] = p
            rows[key] = d
    out = list(rows.values())
    out.sort(key=lambda r: (LIB_ORDER.index(r["lib"])
                            if r["lib"] in LIB_ORDER else 99,
                            METHOD_ORDER.index(r.get("label", ""))
                            if r.get("label") in METHOD_ORDER else 99,
                            r.get("tag", "")))
    return out


def _tok(r):
    t = r.get("tokens")
    if t is None:
        return "N/A"
    if isinstance(t, dict):
        if not t.get("calls"):
            return "0"
        return (f"{t.get('calls', 0)} 次 / "
                f"{(t.get('prompt', 0) or 0) + (t.get('completion', 0) or 0)}")
    return str(t)


def _cov(r):
    c = r.get("coverage") or {}
    pct = c.get("percent")
    if pct is None:
        return "-", "-", "-"
    return (f"{c.get('covered_lines', 0)}", f"{c.get('num_statements', 0)}",
            f"{pct:.2f}%")


def _timing(r):
    t = r.get("timing") or {}
    return (fmt_secs(t.get("gen_seconds")), fmt_secs(t.get("coverage_seconds")),
            fmt_secs(r.get("seconds")))


def _row(r):
    cov_lines, cov_stmts, cov_pct = _cov(r)
    gen, cov_s, total = _timing(r)
    status = r.get("status", "?")
    if status != "completed":
        status = status + "*"
    return {
        "method": r.get("label", r.get("method")),
        "lib": r["lib"],
        "tag": r.get("tag", ""),
        "status": status,
        "programs": r.get("programs", 0),
        "apis_planned": r.get("apis_planned"),
        "apis_attempted": r.get("apis_attempted"),
        "api_strict": r.get("api_strict"),
        "api_loose": r.get("api_loose"),
        "cov_lines": cov_lines,
        "cov_stmts": cov_stmts,
        "cov_pct": cov_pct,
        "tokens": _tok(r),
        "gen_seconds": gen,
        "coverage_seconds": cov_s,
        "total_seconds": total,
    }


SERIES_COLS = ["timestamp", "elapsed_s", "tested_samples", "apis_done",
                "phase", "covered_lines", "num_statements", "coverage_pct",
                "coverage_source", "tokens_total", "final"]


def _plot_compare(per_leg, out_dir):
    """所有腿的 coverage vs tested_samples 对比图（纯 Python SVG）。"""
    series = []
    for label, lib, tag, rows in per_leg:
        pts = [(int(float(r.get("tested_samples") or 0)),
                float(r.get("coverage_pct")))
               for r in rows if r.get("coverage_pct") not in (None, "")]
        if pts:
            series.append((f"{label}/{lib}" + (f"/{tag}" if tag else ""), pts))
    if not series:
        return ""
    try:
        from .svgplot import line_chart
        return line_chart(os.path.join(out_dir, "coverage_vs_samples.svg"),
                          series, title="coverage vs. tested samples",
                          xlabel="executed test samples",
                          ylabel="coverage (%)", logx=True)
    except Exception as e:
        print(f"[report] 绘图跳过（{type(e).__name__}: {e}）")
        return ""


def aggregate_series(results, out_dir, md_rows=12):
    """把所有腿的 coverage 时间序列汇总为一张总表 + 每腿 Markdown 表。"""
    all_rows = []
    per_leg = []
    for r in results:
        d = r.get("dir")
        if not d:
            continue
        p = os.path.join(d, "coverage_series.csv")
        if not os.path.exists(p):
            continue
        rows = []
        try:
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows.append(row)
        except Exception:
            continue
        if not rows:
            continue
        label = r.get("label", r.get("method"))
        lib = r.get("lib", "")
        tag = r.get("tag", "")
        for row in rows:
            row = dict(row)
            row.update({"method": label, "lib": lib, "tag": tag})
            all_rows.append(row)
        per_leg.append((label, lib, tag, rows))
    if not all_rows:
        return {}
    cols = ["method", "lib", "tag"] + SERIES_COLS
    csv_path = os.path.join(out_dir, "coverage_series.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in all_rows:
            w.writerow({k: row.get(k, "") for k in cols})

    md = ["# coverage 时间序列表（time / tested_samples / coverage）", "",
          f"总数据点: {len(all_rows)}；完整数据见 `coverage_series.csv`", ""]
    for label, lib, tag, rows in per_leg:
        md += [f"## {label} / {lib} / {tag or '-'}", ""]
        # 下采样
        if len(rows) > md_rows:
            step = (len(rows) - 1) / max(1, md_rows - 1)
            idx = sorted({min(len(rows) - 1, round(i * step))
                          for i in range(md_rows)})
            picked = [rows[i] for i in idx]
        else:
            picked = rows
        md += ["| 时间 | 已测样本 | 已测API | 阶段 | 覆盖行 | 总行 | 覆盖率 | token |",
               "|---|---|---|---|---|---|---|---|"]
        for row in picked:
            pct = row.get("coverage_pct")
            md.append("| " + " | ".join(str(x) for x in [
                row.get("timestamp"), row.get("tested_samples"),
                row.get("apis_done"), row.get("phase"),
                row.get("covered_lines"), row.get("num_statements"),
                (str(pct) + "%") if pct not in (None, "") else "-",
                row.get("tokens_total"),
            ]) + " |")
        md.append("")
    md_path = os.path.join(out_dir, "coverage_series.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    plot = _plot_compare(per_leg, out_dir)
    return {"csv": csv_path, "md": md_path, "plot": plot,
            "points": len(all_rows), "legs": len(per_leg)}


def write_report(work_root=None, out_dir=None, include_combos=False):
    work_root = work_root or config.WORK_ROOT
    out_dir = out_dir or os.path.join(work_root, "reports")
    os.makedirs(out_dir, exist_ok=True)
    results = scan(work_root)
    if not include_combos:
        results = [r for r in results
                   if r.get("label") != "SF-Combos"]
    rows = [_row(r) for r in results]
    save_json(os.path.join(out_dir, "comparison.json"), {"generated": now_str(),
                                                         "rows": rows,
                                                         "raw": results})

    cols = ["method", "lib", "tag", "status", "programs", "apis_planned",
            "apis_attempted", "api_strict", "api_loose", "cov_lines",
            "cov_stmts", "cov_pct", "tokens", "gen_seconds",
            "coverage_seconds", "total_seconds"]
    head = ["方法", "库", "tag", "状态", "程序数", "计划API", "有测试API",
            "API严", "API宽", "覆盖行", "总行", "覆盖率", "token(调用/总量)",
            "生成耗时", "覆盖耗时", "总耗时"]
    with open(os.path.join(out_dir, "comparison.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})

    lines = ["# 方法对比实验汇总", "",
             f"生成时间: {now_str()}", "",
             "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")

    lines += ["", "## 说明", "",
              "- **API 严**：至少 1 个运行成功程序的 API 数；"
              "**API 宽**：至少 1 个可执行（success/exception）程序的 API 数。",
              "- **覆盖率**：coverage.py 对目标库包的行覆盖；SF 在变异执行时"
              "内联采集（框架 import 也在 coverage 内），基线统一在 CPU 回放。",
              "- **token**：统一 Qwen3-80b 后端的调用次数 / prompt+completion "
              "总量；TitanFuzz 使用本地 incoder-1B（原始配置）与 FreeFuzz（无 LLM）"
              "记为 N/A。",
              "- **状态 \\***：partial 表示该腿有 API 失败或未全部完成，"
              "重跑同一命令会自动续跑。",
              "- FreeFuzz 只覆盖其挖矿库收录的 API（方法固有限制）；"
              "MirrorFuzz 仓库未附带 crash pool，按原实现回退 random generation。",
              ]
    series = aggregate_series(results, out_dir)
    if series:
        lines += ["", "## coverage 时间序列表", "",
                  f"- 总表（time / tested_samples / coverage）："
                  f"`{os.path.basename(series['csv'])}`",
                  f"- 每腿下采样表：`{os.path.basename(series['md'])}`",
                  f"- 共 {series['legs']} 条腿、{series['points']} 个时间点。"]
        if series.get("plot"):
            lines.append(f"- 对比图（coverage vs tested samples）："
                         f"`{os.path.basename(series['plot'])}`")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"[report] -> {out_dir}/comparison.{{json,md,csv}}")
    return rows


if __name__ == "__main__":
    write_report()
