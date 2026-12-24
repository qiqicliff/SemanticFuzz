#!/usr/bin/env python
"""汇总 al_llm pilot 结果：覆盖率（独立重放）、token、时间、程序数。"""
import json, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work", "r1")
RES = os.path.join(ROOT, "results")
ARMS = [("sf", "SF (Qwen80b, 功能变异优先)"),
        ("al-dsv4", "Direct dsv4"),
        ("al-glm", "Direct GLM-5.3-flash"),
        ("al-gpt", "Direct GPT-6-sol")]
VALID = ("success", "exception")


def load(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def main():
    rows = []
    for method, label in ARMS:
        leg = os.path.join(WORK, method, "pytorch")
        r = load(os.path.join(leg, "result.json"), {}) or {}
        cov_re = load(os.path.join(RES, f"{method}_cov.json"), {}) or {}
        cov_in = r.get("coverage") or {}
        tok = r.get("tokens") or {}
        cats = r.get("categories") or {}
        valid = sum(int(cats.get(c, 0) or 0) for c in VALID)
        row = {
            "method": method,
            "label": label,
            "status": r.get("status"),
            "coverage_percent_replay": cov_re.get("percent"),
            "covered_lines_replay": cov_re.get("covered_lines"),
            "num_statements": cov_re.get("num_statements") or cov_in.get("num_statements"),
            "n_dirs_replay": cov_re.get("n_dirs"),
            "coverage_percent_inline": cov_in.get("percent"),
            "covered_lines_inline": cov_in.get("covered_lines"),
            "programs": r.get("programs"),
            "valid_programs": valid,
            "tokens_total": tok.get("total"),
            "tokens_prompt": tok.get("prompt"),
            "tokens_completion": tok.get("completion"),
            "llm_calls": tok.get("calls"),
            "seconds": r.get("seconds"),
            "timing": r.get("timing"),
            "categories": cats,
        }
        rows.append(row)
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "pilot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = ["| 方法 | 覆盖率(重放) | 覆盖行 | 内联覆盖率 | 程序数 | 有效程序 | token | 耗时(s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {label} | {cp}% | {cl} | {ci}% | {p} | {v} | {t} | {s} |".format(
            label=r["label"], cp=r["coverage_percent_replay"], cl=r["covered_lines_replay"],
            ci=r["coverage_percent_inline"], p=r["programs"], v=r["valid_programs"],
            t=r["tokens_total"], s=r["seconds"]))
    md = "\n".join(lines)
    with open(os.path.join(RES, "pilot_table.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
