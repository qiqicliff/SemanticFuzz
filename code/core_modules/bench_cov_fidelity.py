"""覆盖率保真对比：融合单进程测量（现状） vs 逐变体独立测量。

背景：融合执行"一次导入多代码同测"省掉每案库导入，但 coverage 只在
进程正常退出时落盘——SIGSEGV/SIGABRT 崩溃走不了 atexit，该子进程"上次
保存以来的全部数据"丢失。本实验对同一批 10 API / 138 变体测三方案：

    F1 融合·退出时保存   现状（SF_COV_DIR，无增量保存）
    F2 融合·逐案增量保存 harness 每案后 Coverage.current().save()
                        （SF_COV_INCSAVE=1，崩溃只丢当前案）
    P 逐变体独立子进程   每案一次导入 + coverage（无损基线，付 N 次导入）

指标：总墙钟、每 API 与全局 union 的覆盖行数/语句数/pct、崩溃案数。
产出 r1/companion_benchmark/cov_fidelity_{report.md, results.json}。

用法（FreeFuzz 解释器）: python bench_cov_fidelity.py [--apis 10]
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

R1 = "/path/to/work/2026/SF/r1"
BENCH = os.path.join(R1, "companion_benchmark", "cov_fidelity")
PY = sys.executable
CASE_TIMEOUT = 300

import companion                           # noqa: E402
from companion import DEFAULT_SOURCE       # noqa: E402
import fused_fuzz                          # noqa: E402


def pick_api_dirs(n_apis):
    """与 benchmark_companion 同款确定性挑选（保证同 10 API）。"""
    out = []
    root = os.path.join(R1, "oneflow", "mutated_codes_oneflow")
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        mutants = [f for f in os.listdir(d)
                   if f.endswith(".py") and f != fused_fuzz.HARNESS]
        if 5 <= len(mutants) <= 40:
            out.append((name, d, len(mutants)))
        if len(out) >= n_apis:
            break
    return out


def fresh_copy(dst_dir, src_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        if f.endswith(".py") and f != fused_fuzz.HARNESS:
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))


def totals_of(cov_dir):
    """合并 cov_dir 内 .coverage.* 并返回 totals（无数据返回 None）。"""
    return companion._combine_coverage(cov_dir)


def union_totals(cov_dirs):
    """把多个 cov_dir 的合并态 .coverage 再 union 成全局 totals。"""
    try:
        import coverage
    except ImportError:
        return None
    paths = [os.path.join(c, ".coverage")
             for c in cov_dirs if os.path.exists(os.path.join(c, ".coverage"))]
    if not paths:
        return None
    with tempfile.TemporaryDirectory() as td:
        df = os.path.join(td, ".coverage")
        c = coverage.Coverage(data_file=df)
        c.combine(data_paths=paths, strict=False)
        c.save()
        c2 = coverage.Coverage(data_file=df)
        c2.load()
        rep = os.path.join(td, "rep.json")
        c2.json_report(outfile=rep)
        r = json.load(open(rep, encoding="utf-8"))
        t = r.get("totals") or {}
        return {"covered_lines": t.get("covered_lines", 0),
                "num_statements": t.get("num_statements", 0),
                "pct": round(t.get("percent_covered", 0.0), 2),
                "files": len(r.get("files") or {})}


def run_fused_scheme(tag, copies, inc_save):
    """F1/F2：逐 API 融合执行，coverage 数据按 API 分目录收集。"""
    if inc_save:
        os.environ["SF_COV_INCSAVE"] = "1"
    else:
        os.environ.pop("SF_COV_INCSAVE", None)
    per_api, cov_dirs, t_all = {}, {}, time.time()
    for api, src, _ in copies:
        run_dir = os.path.join(BENCH, tag, api)
        fresh_copy(run_dir, src)
        cov_dir = os.path.join(run_dir, "cov_data")
        os.makedirs(cov_dir, exist_ok=True)
        os.environ["SF_COV_DIR"] = cov_dir
        t0 = time.time()
        counts = fused_fuzz.run_fused(run_dir, os.path.join(BENCH, tag, "res"))
        secs = time.time() - t0
        os.environ.pop("SF_COV_DIR", None)
        per_api[api] = {"seconds": round(secs, 2), "cases": counts["cases"],
                        "runerror": counts["runerror"],
                        "runcrash": counts["runcrash"],
                        "timeout": counts["timeout"],
                        "cov": totals_of(cov_dir)}
        cov_dirs[api] = cov_dir
        c = per_api[api]["cov"]
        print(f"  [{tag}] {api}: {secs:.1f}s covered="
              f"{c['covered_lines'] if c else 0} err={counts['runerror']}",
              flush=True)
    os.environ.pop("SF_COV_INCSAVE", None)
    return {"total_s": round(time.time() - t_all, 2), "per_api": per_api,
            "union": union_totals(list(cov_dirs.values())),
            "cov_dirs": {k: v for k, v in cov_dirs.items()}}


def run_percase_scheme(copies):
    """P：每案独立子进程 + coverage（无损基线，每案付一次库导入）。"""
    per_api, cov_dirs, t_all = {}, {}, time.time()
    for api, src, _ in copies:
        run_dir = os.path.join(BENCH, "P", api)
        fresh_copy(run_dir, src)
        cov_dir = os.path.join(run_dir, "cov_data")
        os.makedirs(cov_dir, exist_ok=True)
        mutants = sorted(f for f in os.listdir(run_dir)
                         if f.endswith(".py"))
        n_crash = n_to = 0
        t0 = time.time()
        for m in mutants:
            out_f = err_f = None
            try:
                out_f = tempfile.TemporaryFile(mode="w+")
                err_f = tempfile.TemporaryFile(mode="w+")
                proc = subprocess.Popen(
                    [PY, "-m", "coverage", "run", "--parallel-mode",
                     f"--source={DEFAULT_SOURCE}",
                     f"--data-file={os.path.join(cov_dir, '.coverage')}",
                     os.path.join(run_dir, m)],
                    stdout=out_f, stderr=err_f, text=True,
                    start_new_session=True)
                try:
                    proc.wait(timeout=CASE_TIMEOUT)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    try:
                        proc.wait(timeout=30)
                    except Exception:
                        pass
                    rc, n_to = None, n_to + 1
                if rc is not None and rc < 0:
                    n_crash += 1
            finally:
                for f in (out_f, err_f):
                    try:
                        if f is not None:
                            f.close()
                    except Exception:
                        pass
        secs = time.time() - t0
        per_api[api] = {"seconds": round(secs, 2), "cases": len(mutants),
                        "crash": n_crash, "timeout": n_to,
                        "cov": totals_of(cov_dir)}
        cov_dirs[api] = cov_dir
        c = per_api[api]["cov"]
        print(f"  [P] {api}: {secs:.1f}s covered="
              f"{c['covered_lines'] if c else 0} crash={n_crash}", flush=True)
    return {"total_s": round(time.time() - t_all, 2), "per_api": per_api,
            "union": union_totals(list(cov_dirs.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apis", type=int, default=10)
    args = ap.parse_args()

    shutil.rmtree(BENCH, ignore_errors=True)
    os.makedirs(BENCH, exist_ok=True)
    os.environ["SF_FUZZ_TIMEOUT"] = "300"
    copies = pick_api_dirs(args.apis)
    n_cases = sum(m for _, _, m in copies)
    print(f"[fidelity] 同一批 {len(copies)} API / {n_cases} 变体", flush=True)

    print("[fidelity] F1 融合·退出时保存（现状）", flush=True)
    f1 = run_fused_scheme("F1", copies, inc_save=False)
    print(f"  F1 总墙钟 {f1['total_s']}s, union={f1['union']}", flush=True)

    print("[fidelity] F2 融合·逐案增量保存", flush=True)
    f2 = run_fused_scheme("F2", copies, inc_save=True)
    print(f"  F2 总墙钟 {f2['total_s']}s, union={f2['union']}", flush=True)

    print("[fidelity] P 逐变体独立子进程（基线）", flush=True)
    p = run_percase_scheme(copies)
    print(f"  P 总墙钟 {p['total_s']}s, union={p['union']}", flush=True)

    def cov_line(s):
        return (f"{s['covered_lines']}/{s['num_statements']}"
                f" ({s['pct']}%)" if s else "0/0 (0%)")

    up, uf1, uf2 = p["union"], f1["union"], f2["union"]
    loss1 = loss2 = 0.0
    if up and up["covered_lines"]:
        loss1 = 100 * (up["covered_lines"]
                       - (uf1 or {}).get("covered_lines", 0)) / up["covered_lines"]
        loss2 = 100 * (up["covered_lines"]
                       - (uf2 or {}).get("covered_lines", 0)) / up["covered_lines"]

    md = ["# 覆盖率保真对比：融合单进程 vs 逐变体独立（同 10 API / "
          f"{n_cases} 变体）", "",
          "背景：融合模式一进程跑全部变体，SIGSEGV/SIGABRT 崩溃走不了 "
          "atexit——coverage 退出时保存会丢该子进程全部数据。", "",
          "| 方案 | 总墙钟 | union 覆盖 | 覆盖丢失 vs P |",
          "|---|---|---|---|",
          f"| P 逐变体独立（基线） | {p['total_s']}s | {cov_line(up)} | - |",
          f"| F1 融合·退出时保存（现状） | {f1['total_s']}s | "
          f"{cov_line(uf1)} | **{loss1:.1f}%** |",
          f"| F2 融合·逐案增量保存 | {f2['total_s']}s | "
          f"{cov_line(uf2)} | {loss2:.1f}% |", "",
          f"- F2 相对 F1 提速归零成本: {f2['total_s'] - f1['total_s']:+.1f}s"
          f"（增量 save 的代价）",
          f"- P 比 F1 慢 {p['total_s'] - f1['total_s']:.0f}s"
          f"（每案一次库导入，即融合方案最初省掉的成本）", "",
          "## 每 API 明细", "",
          "| API | 变体 | F1 秒/覆盖 | F2 秒/覆盖 | P 秒/覆盖 | F1 崩溃案 |",
          "|---|---|---|---|---|---|"]
    for api, _, m in copies:
        a1, a2, ap_ = f1["per_api"][api], f2["per_api"][api], p["per_api"][api]
        md.append(
            f"| {api} | {m} | {a1['seconds']}s/{a1['cov']['covered_lines'] if a1['cov'] else 0}"
            f" | {a2['seconds']}s/{a2['cov']['covered_lines'] if a2['cov'] else 0}"
            f" | {ap_['seconds']}s/{ap_['cov']['covered_lines'] if ap_['cov'] else 0}"
            f" | {a1['runerror']} |")

    os.makedirs(BENCH, exist_ok=True)
    with open(os.path.join(BENCH, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(BENCH, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"F1": f1, "F2": f2, "P": p, "n_cases": n_cases,
                   "loss_pct": {"F1": round(loss1, 1), "F2": round(loss2, 1)}},
                  f, ensure_ascii=False, indent=2)
    print(f"[fidelity] 报告 -> {os.path.join(BENCH, 'report.md')}", flush=True)


if __name__ == "__main__":
    main()
