#!/usr/bin/env python
"""独立重放测量若干腿的并集覆盖率（绕开 r2 历史 merge 覆盖问题）。

对每个腿的 mutated_codes_<lib>/<dir>/__fused__.py 用 sf_cov_wrapper 重新执行，
逐目录读取 coverage 数据（直接 coverage API get_data().lines()，不做 json_report
源码分析，速度快），取 (文件,行) 并集；多个腿直接合并。

用法：
  python measure_legs_cov.py --legs <leg1,leg2> --lib pytorch --out out.json \
      [--stmts 274742] --workers 4 --timeout 180
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = "/home/zhourongkui/work/2026/SF/sf3/r2"
WRAP = os.path.join(R2, "r2core", "sf_cov_wrapper.py")
ENVS = {
    "pytorch": {
        "python": "/home/zhourongkui/work/2025/DLF/cov0717/torch240/.venv/bin/python",
        "source": "/home/zhourongkui/work/2025/DLF/cov0717/torch240/.venv/lib/python3.9/site-packages/torch",
    },
    "tensorflow": {
        "python": "/home/zhourongkui/work/2025/DLF/cov0717/tf_e/.venv/bin/python",
        "source": "/home/zhourongkui/work/2025/DLF/cov0717/tf_e/.venv/lib/python3.10/site-packages/tensorflow",
    },
    "oneflow": {
        "python": "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python",
        "source": "/home/zhourongkui/.conda/envs/FreeFuzz/lib/python3.9/site-packages/oneflow",
    },
}


def load_json(p, d=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def run_one(py, source, lib, fused, data_file, timeout):
    cmd = [py, WRAP, "--lib", lib, "--source", source,
           "--data-file", data_file, "--", fused, "0", "1000000"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       start_new_session=True)
        return os.path.exists(data_file)
    except subprocess.TimeoutExpired:
        return os.path.exists(data_file)
    except Exception:
        return False


_REPORT_CODE = (
    "import coverage,sys,json\n"
    "c=coverage.Coverage(data_file=sys.argv[1]);c.load()\n"
    "d=c.get_data();out={}\n"
    "for f in d.measured_files():\n"
    "    ls=d.lines(f)\n"
    "    if ls: out[f]=sorted(ls)\n"
    "json.dump(out, open(sys.argv[2],'w'))\n"
)


def report_lines(py, data_file, json_file, timeout=300):
    """读取 coverage 数据文件 -> {file: [lines]}（直接 API，不做源码分析）。"""
    try:
        subprocess.run([py, "-c", _REPORT_CODE, data_file, json_file],
                       capture_output=True, text=True, timeout=timeout)
    except Exception:
        return set()
    d = load_json(json_file, {}) or {}
    lines = set()
    for f, lns in d.items():
        for ln in lns or []:
            lines.add((f, int(ln)))
    return lines


def _stmts_from_leg(leg):
    r = load_json(os.path.join(leg, "result.json"), {}) or {}
    return (r.get("coverage") or {}).get("num_statements")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--stmts", type=int, default=0)
    args = ap.parse_args()
    env = ENVS[args.lib]
    legs = [x.strip() for x in args.legs.split(",") if x.strip()]

    dirs = []
    for leg in legs:
        mut = os.path.join(leg, f"mutated_codes_{args.lib}")
        if not os.path.isdir(mut):
            continue
        for d in sorted(os.listdir(mut)):
            fused = os.path.join(mut, d, "__fused__.py")
            if os.path.exists(fused):
                dirs.append((leg, d, fused))
    outdir = os.path.join(ROOT, "results_fast",
                          f"legcov_{os.path.basename(os.path.dirname(legs[0]))}_{args.lib}")
    os.makedirs(outdir, exist_ok=True)
    print(f"[legcov] {args.lib}: {len(legs)} 腿, {len(dirs)} 目录", flush=True)

    def _one(item):
        leg, d, fused = item
        tag = os.path.basename(os.path.dirname(leg)) + "__" + d
        df = os.path.join(outdir, f"{tag}.coverage")
        ok = run_one(env["python"], env["source"], args.lib, fused, df,
                     args.timeout)
        return tag, df, ok

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, it) for it in dirs]
        for fut in as_completed(futs):
            results.append(fut.result())

    union = set()
    n_ok = 0
    # 并行读取 coverage 数据（纯 API，无源码分析）
    todo = [(tag, df) for tag, df, ok in results if ok and os.path.exists(df)]
    with ThreadPoolExecutor(max_workers=min(4, max(1, args.workers))) as ex:
        futs = {ex.submit(report_lines, env["python"], df,
                          os.path.join(outdir, f"{tag}.json")): tag
                for tag, df in todo}
        for fut in as_completed(futs):
            try:
                union |= fut.result()
                n_ok += 1
            except Exception:
                pass
    stmts = args.stmts or None
    if not stmts:
        for leg in legs:
            stmts = _stmts_from_leg(leg)
            if stmts:
                break
    covered = len(union)
    pct = round(covered / stmts * 100, 4) if stmts else None
    out = {"lib": args.lib, "legs": legs, "n_dirs": len(dirs),
           "n_dirs_ok": n_ok, "covered_lines": covered,
           "num_statements": stmts, "percent": pct}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[legcov] {args.lib}: covered={covered}/{stmts} = {pct}% "
          f"(dirs {n_ok}/{len(dirs)}) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
