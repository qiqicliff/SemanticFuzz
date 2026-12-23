#!/usr/bin/env python
"""RQ4 消融表生成器（读各腿 result.json，输出 LaTeX 片段 + 公平性审计）。

基线口径（用户确认 2026-11-18）：RQ4 的 SF 行 = 各腿消融体所复用上游的
同一单次 SF 全量运行（PT/TF = work/full/sf/*；OF = ablfull/sf/oneflow），
并在脚注中说明 TF 基线变异在 23.8% 目录处停止（下限）；与 RQ1 的多轮
并集数字（93,252 / 123,072）不同，脚注说明。

用法：python collect_rq4.py  [--tex PATH]   # 打印片段；--tex 写文件
"""
import json
import os
import sys

BASE = "/path/to/work/2026/SF"
FULL = f"{BASE}/r2/work/full/sf"
ABL = f"{BASE}/sf3/r2/work/ablfull"

LEG = {
    ("SF", "pytorch"): f"{FULL}/pytorch",
    ("SF", "tensorflow"): f"{FULL}/tensorflow",
    ("SF", "oneflow"): f"{ABL}/sf/oneflow",
    ("SF-Direct", "pytorch"): f"{ABL}/sf-direct/pytorch",
    ("SF-Direct", "tensorflow"): f"{ABL}/sf-direct/tensorflow",
    ("SF-Direct", "oneflow"): f"{ABL}/sf-direct/oneflow",
    ("SF-NoBoundary", "pytorch"): f"{ABL}/sf-no_boundary/pytorch",
    ("SF-NoBoundary", "tensorflow"): f"{ABL}/sf-no_boundary/tensorflow",
    ("SF-NoBoundary", "oneflow"): f"{ABL}/sf-no_boundary/oneflow",
}


def load_leg(d):
    rj = os.path.join(d, "result.json")
    cj = os.path.join(d, "coverage", "coverage.json")
    out = {"dir": d, "exists": os.path.exists(rj)}
    if not out["exists"]:
        return out
    r = json.load(open(rj, encoding="utf-8"))
    cov = None
    if os.path.exists(cj):
        cov = json.load(open(cj, encoding="utf-8"))
    out.update({
        "status": r.get("status"),
        "covered": (cov or {}).get("covered_lines"),
        "nstmt": (cov or {}).get("num_statements"),
        "pct": round((cov or {}).get("percent", 0.0), 2),
        "api_strict": r.get("api_strict"),
        "apis_attempted": r.get("apis_attempted"),
        "programs": r.get("programs"),
    })
    return out


def fmt(v, spec="{:,}"):
    if v is None:
        return "—"
    return spec.format(v)


def build_table(only=None):
    rows = []
    for method in ("SF", "SF-Direct", "SF-NoBoundary"):
        for lib in ("pytorch", "tensorflow", "oneflow"):
            if only and lib not in only:
                continue
            info = load_leg(LEG[(method, lib)])
            rows.append((method, lib, info))
    return rows


def audit():
    """公平性审计：同 API 数、同上游（sha256）、同变异配置。"""
    from hashlib import sha256
    rep = []
    for (m, lib), d in sorted(LEG.items()):
        if m == "SF":
            continue
        src = LEG[("SF", lib)]
        entry = {"leg": f"{m}/{lib}", "dir": d}
        for fn in ("apis_planned.txt", "help.jsonl", "extract.jsonl",
                   "decompose.jsonl"):
            a, b = os.path.join(d, fn), os.path.join(src, fn)
            if not os.path.exists(a):
                entry[fn] = "MISSING"
            elif not os.path.exists(b):
                entry[fn] = "src missing"
            else:
                ha = sha256(open(a, "rb").read()).hexdigest()[:12]
                hb = sha256(open(b, "rb").read()).hexdigest()[:12]
                entry[fn] = f"same={ha == hb} ({ha})"
        if m == "SF-NoBoundary":
            a, b = os.path.join(d, "seeds"), os.path.join(src, "seeds")
            na = sum(len(fs) for _, _, fs in os.walk(a)) if os.path.isdir(a) else -1
            nb = sum(len(fs) for _, _, fs in os.walk(b)) if os.path.isdir(b) else -1
            entry["seeds_filecount"] = f"abl={na} base={nb} same={na == nb}"
        rep.append(entry)
    return rep


def main():
    only = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "--tex" else None
    only = [x for x in (only or "").split(",")] if only else None
    rows = build_table(only)
    print(f"{'method':14s} {'lib':12s} {'status':16s} {'cov/nstmt':>20s} "
          f"{'pct':>7s} {'strict':>7s} {'progs':>9s}")
    for m, lib, i in rows:
        cov = f"{fmt(i.get('covered'))}/{fmt(i.get('nstmt'))}" \
            if i["exists"] else "PENDING"
        print(f"{m:14s} {lib:12s} {str(i.get('status', '—')):16s} {cov:>20s} "
              f"{fmt(i.get('pct'), '{:.2f}'):>7s} {fmt(i.get('api_strict')):>7s} "
              f"{fmt(i.get('programs')):>9s}")
    print("\n=== fairness audit (ablation legs vs same-run SF baseline) ===")
    for e in audit():
        print(json.dumps(e, ensure_ascii=False))


if __name__ == "__main__":
    main()
