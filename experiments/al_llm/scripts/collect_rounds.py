#!/usr/bin/env python
"""汇总 3 轮（round1/2/3）SF vs dsv4 vs gpt 的覆盖率/token/时间/程序数。"""
import json, os, statistics, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
RES = os.path.join(ROOT, "results")
ROUNDS = [1, 2, 3]
ARMS = [("sf", "SF (Qwen80b, 功能变异优先)"),
        ("al-dsv4", "Direct dsv4"),
        ("al-gpt", "Direct GPT-6-sol")]
VALID = ("success", "exception")


def load(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def cov_path(rnd, method):
    if rnd == 1:
        return os.path.join(RES, f"{method}_cov.json")
    return os.path.join(RES, f"r{rnd}_{method}_cov.json")


def row_for(rnd, method, label):
    tag = f"r{rnd}"
    leg = os.path.join(WORK, tag, method, "pytorch")
    r = load(os.path.join(leg, "result.json"), {}) or {}
    cov = load(cov_path(rnd, method), {}) or {}
    tok = r.get("tokens") or {}
    cats = r.get("categories") or {}
    return {
        "round": rnd, "method": method, "label": label,
        "status": r.get("status"),
        "coverage_percent": cov.get("percent"),
        "covered_lines": cov.get("covered_lines"),
        "num_statements": cov.get("num_statements"),
        "coverage_inline": (r.get("coverage") or {}).get("percent"),
        "programs": r.get("programs"),
        "valid_programs": sum(int(cats.get(c, 0) or 0) for c in VALID),
        "tokens_total": tok.get("total"),
        "tokens_prompt": tok.get("prompt"),
        "tokens_completion": tok.get("completion"),
        "seconds": r.get("seconds"),
        "categories": cats,
    }


def agg(rows):
    out = {}
    for method, label in ARMS:
        rs = [x for x in rows if x["method"] == method
              and x["coverage_percent"] is not None]
        if not rs:
            out[method] = {"label": label, "n": 0}
            continue
        def mean(k):
            v = [x[k] for x in rs if x.get(k) is not None]
            return round(sum(v) / len(v), 4) if v else None
        out[method] = {
            "label": label, "n": len(rs),
            "coverage_percent_mean": mean("coverage_percent"),
            "coverage_percent_rounds": [x["coverage_percent"] for x in rs],
            "covered_lines_mean": round(mean("covered_lines") or 0, 1),
            "tokens_mean": round(mean("tokens_total") or 0, 1),
            "tokens_rounds": [x["tokens_total"] for x in rs],
            "seconds_mean": round(mean("seconds") or 0, 1),
            "seconds_rounds": [x["seconds"] for x in rs],
            "programs_mean": round(mean("programs") or 0, 1),
            "valid_programs_mean": round(mean("valid_programs") or 0, 1),
            "programs_rounds": [x["programs"] for x in rs],
        }
    return out


def main():
    rows = []
    for rnd in ROUNDS:
        for method, label in ARMS:
            rows.append(row_for(rnd, method, label))
    a = agg(rows)
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rows": rows, "agg": a}
    with open(os.path.join(RES, "rounds_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = ["## 逐轮", "",
             "| 轮 | 方法 | 覆盖率(重放) | 覆盖行 | 程序 | 有效程序 | token | 耗时(s) |",
             "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| r{x['round']} | {x['label']} | "
                     f"{x['coverage_percent']}% | {x['covered_lines']} | "
                     f"{x['programs']} | {x['valid_programs']} | "
                     f"{x['tokens_total']} | {x['seconds']} |")
    lines += ["", "## 3 轮均值", "",
              "| 方法 | 覆盖率均值 | 各轮覆盖率 | token 均值 | 耗时均值(s) | 程序均值 |",
              "|---|---|---|---|---|---|"]
    for method, label in ARMS:
        z = a[method]
        if not z.get("n"):
            continue
        lines.append(f"| {label} | {z['coverage_percent_mean']}% | "
                     f"{z['coverage_percent_rounds']} | {z['tokens_mean']} | "
                     f"{z['seconds_mean']} | {z['programs_mean']} |")
    md = "\n".join(lines)
    with open(os.path.join(RES, "rounds_table.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
