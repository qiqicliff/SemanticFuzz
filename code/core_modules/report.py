"""
从 analysis.json 渲染最终 markdown 报告（与 evaluate/unit/report.py 一致）。

写入 output/report.md：
  - overall + 分库的组合数量与有效性分布
  - |C_full| 与 |U| 的直方图表
  - 组合空间最大的 top-k API 明细
"""

import json
import logging
import os

import config
from analyze import HIST_BUCKETS

log = logging.getLogger("sf.report")


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return f"{v:,}"


def _ratio_table(title, s):
    lines = [f"### {title}", "",
             "| Metric | Value |",
             "| --- | --- |",
             f"| #APIs | {s['n']:,} |",
             f"| min | {_fmt(s['min'])} |",
             f"| median | {_fmt(s['median'])} |",
             f"| mean | {_fmt(s['mean'])} |",
             f"| max | {_fmt(s['max'])} |",
             f"| p90 | {_fmt(s['p90'])} |",
             f"| p95 | {_fmt(s['p95'])} |",
             f"| p99 | {_fmt(s['p99'])} |", ""]
    return "\n".join(lines)


def _hist_table(title, hist):
    lines = [f"### {title}", "",
             "| Bucket | #APIs |",
             "| --- | --- |"]
    for _, _, label in HIST_BUCKETS:
        lines.append(f"| {label} | {hist.get(label, 0):,} |")
    lines.append("")
    return "\n".join(lines)


def _lib_section(lib, s):
    out = [f"## {lib}", "",
           f"- APIs with combination data: {s['n_apis']:,}",
           f"- APIs with any pruned combination (binding/type-incompat/dependency): {s['n_apis_pruned']:,}",
           ""]
    out.append(_ratio_table("theoretical |C_full| (before type-binding)", s["full_count"]))
    out.append(_ratio_table("|U| (valid combination count after binding + pruning)", s["valid_count"]))
    out.append(_hist_table("|U| histogram", s["valid_hist"]))
    out.append(_ratio_table("validity ratio  |U| / |C_full|", s["validity_ratio"]))
    if s.get("prune_reasons"):
        out.append("### Prune reasons")
        out.append("")
        out.append("| Reason | #combinations removed |")
        out.append("| --- | --- |")
        for k, v in sorted(s["prune_reasons"].items(), key=lambda x: -x[1]):
            out.append(f"| {k} | {v:,} |")
        out.append("")
    return "\n".join(out)


def _topk_detail(lib, k=15, combos_path: str = None):
    """列出理论全组合空间最大的 API。"""
    path = combos_path or config.lib_files(lib)["combos"]
    records = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    records[d["api_name"]] = d  # 后写覆盖（去重）
                except json.JSONDecodeError:
                    pass
    records = list(records.values())
    records.sort(key=lambda r: r.get("full_count", 0), reverse=True)
    if not records:
        return ""
    lines = [f"### {lib} — top-{min(k, len(records))} largest theoretical combination spaces", "",
             "| API | |V_d| | |V_c| | |V_p| | |V_f| | |V_e| | |C_full| | |U| | ratio |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in records[:k]:
        c = r.get("cardinalities", {})
        ratio = r.get("validity_ratio")
        lines.append(
            f"| `{r['api_name']}` | {c.get('d', 1)} | {c.get('c', 1)} | "
            f"{c.get('p', 1):,} | {c.get('f', 1)} | {c.get('e', 1)} | "
            f"{r['full_count']:,} | {r['valid_count']:,} | {_fmt(ratio)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render(analysis_path: str = None, out_path: str = None,
           combos_paths: dict = None):
    analysis_path = analysis_path or config.ANALYSIS_JSON
    out_path = out_path or config.REPORT_MD
    combos_paths = combos_paths or {}

    with open(analysis_path, encoding="utf-8") as f:
        data = json.load(f)

    lines = [
        "# Semantic-Unit Combination Evaluation — Report",
        "",
        "Full combination space `C_full = V_d x V_c x V_p x V_f x V_e` over the five",
        "semantic units (Definition, Syntactic Constraint, Parameters, Functionality,",
        "Example), followed by syntax-error pruning (type compatibility, parameter",
        "dependency, value-range) to obtain the valid space `U`.",
        "",
        _lib_section("overall", data["overall"]),
        _lib_section("pytorch", data["pytorch"]),
        _lib_section("tensorflow", data["tensorflow"]),
        _topk_detail("pytorch", combos_path=combos_paths.get("pytorch")),
        _topk_detail("tensorflow", combos_path=combos_paths.get("tensorflow")),
    ]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info("report -> %s", out_path)
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    render()
