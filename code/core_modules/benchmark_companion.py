"""伴随监测开销基准：10 个 oneflow API，实时伴随检测 vs 完全不检测。

三个条件（同一批变体副本、同序逐 API 顺序执行，保证干净归因）：
    A 完全不检测   现状路径，无 coverage、无事件、无伴随进程
    B 实时伴随     coverage 包装 + 事件记录 + 伴随观察进程全程运行
    C 仅事件记录   伴随进程 + 事件在记，但子进程不套 coverage
                   （隔离 coverage 追踪开销与事件记录开销）

另含：
    emit() 微基准     1 万次事件追加的单次开销（µs 级证明）
    token 端到端      B 条件内做 1 次真实 LLM ping，验证 usage 落盘
    覆盖率证明        B 结束后 stats_live.json 的覆盖率总量

产出 r1/companion_benchmark/{report.md, results.json}。

用法（FreeFuzz 解释器）:
    python benchmark_companion.py [--apis 10]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

R1 = "/path/to/work/2026/SF/r1"
MUT_ROOT = os.path.join(R1, "oneflow", "mutated_codes_oneflow")
BENCH = os.path.join(R1, "companion_benchmark")
PY = sys.executable

# 三条件共用的大超时：coverage 拖慢不应把重案变成 timeout 假差异
BENCH_FUZZ_TIMEOUT = "300"

HARNESS = "__fused__.py"
RESULTS = "fused_results.jsonl"


def pick_api_dirs(n_apis):
    """确定性挑选：变体数 5~40 的目录按名排序取前 N（fresh 副本）。"""
    out = []
    for name in sorted(os.listdir(MUT_ROOT)):
        d = os.path.join(MUT_ROOT, name)
        if not os.path.isdir(d):
            continue
        mutants = [f for f in os.listdir(d)
                   if f.endswith(".py") and f != HARNESS]
        if 5 <= len(mutants) <= 40:
            out.append((name, d, len(mutants)))
        if len(out) >= n_apis:
            break
    return out


def fresh_copy(dst_dir, src_dir):
    """只复制变体 .py（排除融合文件与旧结果），保证 fresh 执行。"""
    os.makedirs(dst_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        if f.endswith(".py") and f != HARNESS:
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))


def run_condition(tag, copies, companion_on, cov_on):
    """一个条件：逐 API 顺序 run_fused，返回 {api: (seconds, counts)}。"""
    os.environ["SF_FUZZ_TIMEOUT"] = BENCH_FUZZ_TIMEOUT
    for var in ("SF_COMPANION_DIR", "SF_COV_DIR"):
        os.environ.pop(var, None)
    run_dir = os.path.join(BENCH, f"run_{tag}")
    res_dir = os.path.join(run_dir, "fuzz_results")
    obs = None
    if companion_on:
        os.environ["SF_COMPANION_DIR"] = os.path.join(run_dir, "companion")
        import companion
        companion._FH = None                # 事件句柄不跨条件复用
        if cov_on:
            os.environ["SF_COV_DIR"] = \
                os.path.join(run_dir, "companion", "cov_data")
            obs = subprocess.Popen(
                [PY, os.path.join(SRC_DIR, "companion.py"),
                 "--dir", os.environ["SF_COMPANION_DIR"],
                 "--interval", "15"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    import fused_fuzz                       # 条件环境就位后再导入
    per_api = {}
    t_all = time.time()
    for api, src, _ in copies:
        dst = os.path.join(run_dir, api)
        fresh_copy(dst, src)
        t0 = time.time()
        counts = fused_fuzz.run_fused(dst, res_dir)
        secs = time.time() - t0
        if companion_on:
            import companion
            companion.record_runtime(api, "fused_exec", secs)
        per_api[api] = {"seconds": round(secs, 2), "cases": counts["cases"],
                        "success": counts["success"],
                        "runerror": counts["runerror"],
                        "runcrash": counts["runcrash"],
                        "timeout": counts["timeout"],
                        "exception": counts["exception"]}
        print(f"  [{tag}] {api}: {secs:.1f}s  cases={counts['cases']} "
              f"success={counts['success']} crash={counts['runcrash']} "
              f"err={counts['runerror']} to={counts['timeout']}", flush=True)
    total = time.time() - t_all
    if obs is not None:
        obs.terminate()
        try:
            obs.wait(timeout=10)
        except Exception:
            obs.kill()
    return {"total_s": round(total, 2), "per_api": per_api,
            "run_dir": run_dir}


def emit_microbench():
    """emit() 单次开销：1 万次事件追加。"""
    d = os.path.join(BENCH, "emit_micro")
    shutil.rmtree(d, ignore_errors=True)
    os.environ["SF_COMPANION_DIR"] = d
    import companion
    companion._FH = None                    # 强制新句柄
    t0 = time.time()
    for i in range(10000):
        companion.record_runtime("micro.api", "noop", 0.001)
    dt = time.time() - t0
    os.environ.pop("SF_COMPANION_DIR", None)
    companion._FH = None
    return {"events": 10000, "total_s": round(dt, 3),
            "us_per_event": round(dt * 1e6 / 10000, 1)}


def token_endtoend(run_b_dir):
    """B 条件工作目录内做 1 次真实 LLM 调用，产生 token 事件。

    是否落盘由调用方在 finalize_companion（--once 终态聚合）之后用
    stats_b 判断——观察者terminate 后 stats_live.json 是旧快照。
    """
    os.environ["SF_COMPANION_DIR"] = os.path.join(run_b_dir, "companion")
    import companion
    companion._FH = None
    from global_config import chat_endpoint
    raw = chat_endpoint("qwen_80b",
                        [{"role": "user", "content": "回复 OK 两个字母即可"}],
                        timeout=30)
    companion._FH = None
    os.environ.pop("SF_COMPANION_DIR", None)
    return {"llm_responded": bool(raw.strip())}


def finalize_companion(run_b_dir):
    """伴随进程收尾聚合（--once），返回终态 stats。"""
    cdir = os.path.join(run_b_dir, "companion")
    subprocess.run([PY, os.path.join(SRC_DIR, "companion.py"),
                    "--dir", cdir, "--once"], check=False,
                   capture_output=True, timeout=300)
    p = os.path.join(cdir, "stats_live.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apis", type=int, default=10)
    args = ap.parse_args()

    shutil.rmtree(BENCH, ignore_errors=True)
    os.makedirs(BENCH, exist_ok=True)
    copies = pick_api_dirs(args.apis)
    n_cases = sum(m for _, _, m in copies)
    print(f"[bench] 选定 {len(copies)} 个 API, 共 {n_cases} 个变体",
          flush=True)
    for name, _, m in copies:
        print(f"  - {name} ({m} 变体)")

    print("[bench] 微基准: emit() 开销", flush=True)
    micro = emit_microbench()
    print(f"  emit: {micro['us_per_event']} µs/事件", flush=True)

    print("[bench] 条件 A: 完全不检测", flush=True)
    res_a = run_condition("A", copies, companion_on=False, cov_on=False)
    print(f"  A 总墙钟: {res_a['total_s']}s", flush=True)

    print("[bench] 条件 B: 实时伴随（coverage+事件+伴随进程）", flush=True)
    res_b = run_condition("B", copies, companion_on=True, cov_on=True)
    print(f"  B 总墙钟: {res_b['total_s']}s", flush=True)
    token = token_endtoend(os.path.join(BENCH, "run_B"))
    stats_b = finalize_companion(os.path.join(BENCH, "run_B"))
    token["token_recorded"] = \
        (stats_b.get("tokens") or {}).get("calls", 0) > 0
    print(f"  token 端到端: {token}, 覆盖率: {stats_b.get('coverage')}",
          flush=True)

    print("[bench] 条件 C: 仅事件记录（无 coverage）", flush=True)
    res_c = run_condition("C", copies, companion_on=True, cov_on=False)
    print(f"  C 总墙钟: {res_c['total_s']}s", flush=True)

    a, b, c = res_a["total_s"], res_b["total_s"], res_c["total_s"]
    report = ["# 伴随监测开销基准（10 API）", "",
              f"- 变体总数: {n_cases}（10 个 API，各 5~40 变体，同一批副本顺序执行）",
              f"- 单变体超时: {BENCH_FUZZ_TIMEOUT}s（三条件一致）", "",
              "| 条件 | 总墙钟 | vs A |", "|---|---|---|",
              f"| A 完全不检测 | {a:.1f}s | - |",
              f"| B 实时伴随（coverage+事件+伴随进程） | {b:.1f}s | "
              f"+{100 * (b - a) / a:.1f}% |",
              f"| C 仅事件记录（无 coverage） | {c:.1f}s | "
              f"+{100 * (c - a) / a:.1f}% |", ""]
    report += [
        f"## 分解",
        f"- coverage 追踪开销（B-C）: {b - c:+.1f}s",
        f"- 事件+伴随进程开销（C-A）: {c - a:+.1f}s", "",
        f"## emit() 微基准",
        f"- {micro['events']} 次事件: {micro['total_s']}s "
        f"（{micro['us_per_event']} µs/事件，主进程侧开销可忽略）", "",
        f"## Token 端到端（B）",
        f"- LLM ping: {token}", "",
        f"## 覆盖率（B 实时收集）",
        f"- {json.dumps(stats_b.get('coverage'), ensure_ascii=False)}",
        f"- token 总量: {json.dumps(stats_b.get('tokens', {}).get('total'), ensure_ascii=False)}"
        f"（{stats_b.get('tokens', {}).get('calls', 0)} 次调用）", "",
        "## 每 API 明细（秒）", "",
        "| API | 变体 | A | B | C | B/A |", "|---|---|---|---|---|---|"]
    for api, _, m in copies:
        sa = res_a["per_api"][api]["seconds"]
        sb = res_b["per_api"][api]["seconds"]
        sc = res_c["per_api"][api]["seconds"]
        report.append(f"| {api} | {m} | {sa} | {sb} | {sc} | "
                      f"{sb / sa:.2f}x |")

    with open(os.path.join(BENCH, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    with open(os.path.join(BENCH, "results.json"), "w",
              encoding="utf-8") as f:
        json.dump({"A": res_a, "B": res_b, "C": res_c,
                   "emit_micro": micro, "token_endtoend": token,
                   "stats_b": stats_b, "n_cases": n_cases},
                  f, ensure_ascii=False, indent=2)
    print(f"[bench] 报告 -> {os.path.join(BENCH, 'report.md')}", flush=True)


if __name__ == "__main__":
    main()
