#!/usr/bin/env python
"""RQ4（SF vs SF-Direct，纯"语义分解重组"消融）数据汇总 —— abl2 布局。

口径（与 RQ1 一致）：
  SF 臂        = work/abl2/sf/<lib>          （method=sf, mode=full,
                 sf_direct_fork=1 的 SF 主路径：组合种子 × 功能变体 +
                 AST 白名单边界变异；分类/覆盖率均不含 *_direct 目录）
  SF-Direct 臂 = work/abl2/sf-direct/<lib>   （报告腿：SF 腿 direct_fork
                 产物 —— SF gen_prompt 去"重组后语义单元"后的 direct 种子
                 × 相同变异；独立覆盖率）
两臂共用同一份 100 随机 API（work/abl2/apis/，seed=42）。

程序计数以磁盘为准：
  SF        = mutated_codes_<lib>/*__cN（非 *_direct）目录内 .py 数
  SF-Direct = mutated_codes_<lib>/*_direct 目录内 .py 数
（不含 __fused__.py；__fused__.py 是融合执行器，不是独立变体）

用法：
  <ORCH_PY> collect_ablation.py           # markdown 表
  <ORCH_PY> collect_ablation.py --json    # JSON
"""

import argparse
import json
import os

ABL = "/path/to/work/2026/SF/sf3/r2/work/abl2"
CATS = ("success", "exception", "runerror", "runcrash", "timeout")
ROWS = [
    ("SF", "sf", "pytorch", "PyTorch"),
    ("SF", "sf", "tensorflow", "TF"),
    ("SF", "sf", "oneflow", "OneFlow"),
    ("SF-Direct", "sf-direct", "pytorch", "PyTorch"),
    ("SF-Direct", "sf-direct", "tensorflow", "TF"),
    ("SF-Direct", "sf-direct", "oneflow", "OneFlow"),
]


def leg_dir(method, lib):
    return os.path.join(ABL, method, lib)


def count_programs(leg, lib, direct=False):
    """磁盘程序计数（含种子 + 功能变体 + AST 变体）。"""
    root = os.path.join(leg, f"mutated_codes_{lib}")
    if not os.path.isdir(root):
        return 0
    n = 0
    for name in os.listdir(root):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if direct != name.endswith("_direct"):
            continue
        try:
            n += sum(1 for fn in os.listdir(d)
                     if fn.endswith(".py") and fn != "__fused__.py")
        except OSError:
            pass
    return n


def load(leg, method, lib):
    out = {"method": method, "lib": lib, "status": "missing"}
    rj = os.path.join(leg, "result.json")
    if not os.path.exists(rj):
        return out
    res = json.load(open(rj, encoding="utf-8"))
    cov = None
    cj = os.path.join(leg, "coverage", "coverage.json")
    if os.path.exists(cj):
        try:
            cov = json.load(open(cj, encoding="utf-8"))
        except Exception:
            cov = None
    out.update({
        "status": res.get("status"),
        "coverage_lines": (cov or {}).get("covered_lines"),
        "num_statements": (cov or {}).get("num_statements"),
        "coverage_pct": (cov or {}).get("percent"),
        "programs": count_programs(leg, lib, direct=(method == "sf-direct")),
        "api_strict": res.get("api_strict"),
        "api_loose": res.get("api_loose"),
        "api_with_results": res.get("apis_attempted"),
        "categories": {c: (res.get("categories") or {}).get(c, 0)
                       for c in CATS},
        "wall_s": res.get("seconds"),
        "tokens_total": (res.get("tokens") or {}).get("total"),
    })
    return out


def table(rows):
    hdr = ("| 臂 | 库 | 覆盖率% | 覆盖行 | 语句数 | 程序数 | "
           "api_strict | success | exception | runerror | runcrash | "
           "timeout | 每程序密度(行/程序) |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        if r["status"] == "missing":
            lines.append(f"| {r['method']} | {r['lib']} | - | - | - | - "
                         f"| - | - | - | - | - | - | - (无 result.json) |")
            continue
        cov_l = r["coverage_lines"]
        prog = r["programs"]
        dens = (f"{cov_l / prog:.2f}" if (cov_l and prog) else "-")
        c = r["categories"]
        lines.append(
            f"| {r['method']} | {r['lib']} | {r['coverage_pct']} | "
            f"{cov_l} | {r['num_statements']} | {prog} | {r['api_strict']} "
            f"| {c['success']} | {c['exception']} | {c['runerror']} | "
            f"{c['runcrash']} | {c['timeout']} | {dens} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = [load(leg_dir(m, l), m, l) for m, _l, l, _n in ROWS]
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        print(table(rows))


if __name__ == "__main__":
    main()
