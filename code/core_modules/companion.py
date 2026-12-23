"""模糊测试伴随监测：实时覆盖率 / LLM token 消耗 / 运行时间。

架构（收集不阻塞测试主进程）：
    测试主进程只做两类 µs 级动作——事件追加（emit，写 events.jsonl 一行）
    与 coverage 子进程包装；全部聚合、覆盖率合并、实时快照由独立观察
    进程完成（本文件 ``python companion.py --dir D``）：

        测试主进程                          伴随进程（observer）
        ├─ emit() ──events.jsonl──→        ├─ tail 事件流并聚合
        ├─ coverage 包装子进程              ├─ 合并 cov_data/.coverage.*
        │   → cov_data/.coverage.*         └─ 每 interval 写 stats_live.json
        └─ 零轮询、零聚合

环境变量门控（默认关闭 -> 与无监测路径行为一致）：
    SF_COMPANION_DIR  事件与快照目录（token/运行时收集开关）
    SF_COV_DIR        覆盖率数据目录（fused 子进程 coverage 包装开关）
    SF_COV_SOURCE     coverage --source 包路径（缺省 oneflow site-packages）

事件格式（events.jsonl，每行一个 JSON）：
    {"kind": "token",  "endpoint", "step", "api", "prompt", "completion", "seconds", "ts"}
    {"kind": "runtime", "api", "stage", "seconds", "ts"}
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time

_LOCK = threading.Lock()
_FH = None                                 # 复用的事件文件句柄

DEFAULT_SOURCE = ("/path/to/.conda/envs/FreeFuzz/"
                  "lib/python3.9/site-packages/oneflow")

# step 标识 -> 流水线阶段桶（token 记账口径）：
#   info_extract 信息提取（step2/step3 文档分析、API 交互枚举）
#   seed_gen     种子代码生成（初始代码、组合代码、修复、多类型用例）
#   func_mutate  API 功能变异（LLM 枚举）；边界变异为纯 AST，无 LLM，token 恒 0
STAGE_GROUPS = {
    "step2_extract": "info_extract",
    "step3_decompose": "info_extract",
    "api_interaction": "info_extract",
    "gen": "seed_gen",
    "init_code": "seed_gen",
    "repair": "seed_gen",
    "multi_type_case": "seed_gen",
    "func_mutate": "func_mutate",
}


# ---------------------------------------------------------------------------
# 生产者（测试主进程内联，未启用时零开销）
# ---------------------------------------------------------------------------
def companion_dir():
    """事件目录（SF_COMPANION_DIR）；未启用返回 None。"""
    d = os.environ.get("SF_COMPANION_DIR")
    return d if d else None


def coverage_cfg():
    """覆盖率配置 (cov_dir, source)；未启用返回 (None, None)。"""
    cov_dir = os.environ.get("SF_COV_DIR")
    if not cov_dir:
        return None, None
    return cov_dir, os.environ.get("SF_COV_SOURCE") or DEFAULT_SOURCE


def inc_save_enabled():
    """融合 harness 是否逐案增量保存覆盖率（SF_COV_INCSAVE=1）。

    融合模式一进程跑全部变体，SIGSEGV/SIGABRT 崩溃走不了 atexit——
    退出时保存会让"上次保存以来的全部数据"丢失；逐案 save() 后崩溃
    只丢当前案。默认关闭（保持现状行为）。"""
    return os.environ.get("SF_COV_INCSAVE") == "1"


def emit(kind, **fields):
    """追加一个事件（一行 JSON）；目录未启用直接返回。"""
    d = companion_dir()
    if not d:
        return
    global _FH
    try:
        with _LOCK:
            if _FH is None:
                os.makedirs(d, exist_ok=True)
                _FH = open(os.path.join(d, "events.jsonl"), "a",
                           encoding="utf-8")
            rec = {"kind": kind, "ts": round(time.time(), 3), **fields}
            _FH.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _FH.flush()
    except Exception:
        pass                               # 监测永不影响测试主流程


def record_tokens(endpoint, step="", api="", prompt_tokens=0,
                  completion_tokens=0, seconds=0.0, failed=False):
    emit("token", endpoint=endpoint, step=step, api=api,
         prompt=int(prompt_tokens or 0), completion=int(completion_tokens or 0),
         seconds=round(seconds, 3), failed=bool(failed))


def record_runtime(api, stage, seconds):
    emit("runtime", api=api, stage=stage, seconds=round(seconds, 3))


# ---------------------------------------------------------------------------
# 观察者（伴随进程本体）
# ---------------------------------------------------------------------------
def _tail_events(events_path, offset):
    """增量读取事件文件，返回 (新 offset, token 聚合, 运行时聚合, 事件数)。"""
    tok = {"total": 0, "prompt": 0, "completion": 0, "calls": 0,
           "failed": 0, "seconds": 0.0, "by_step": {}, "by_group": {}}
    run = {"total_s": 0.0, "by_api": {}, "by_stage": {}, "count": 0}
    n = 0
    if not os.path.exists(events_path):
        return offset, tok, run, n
    with open(events_path, encoding="utf-8") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                break
            offset += len(line.encode("utf-8"))   # 手动字节偏移（迭代中 tell 被禁用）
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if e.get("kind") == "token":
                p, c = int(e.get("prompt") or 0), int(e.get("completion") or 0)
                s = float(e.get("seconds") or 0)
                bad = 1 if e.get("failed") else 0
                tok["prompt"] += p
                tok["completion"] += c
                tok["total"] += p + c
                tok["calls"] += 1
                tok["failed"] += bad
                tok["seconds"] += s
                step = e.get("step") or "unknown"
                agg = tok["by_step"].setdefault(
                    step, {"calls": 0, "failed": 0, "prompt": 0,
                           "completion": 0})
                agg["calls"] += 1
                agg["failed"] += bad
                agg["prompt"] += p
                agg["completion"] += c
                gagg = tok["by_group"].setdefault(
                    STAGE_GROUPS.get(step, "other"),
                    {"calls": 0, "failed": 0, "prompt": 0, "completion": 0})
                gagg["calls"] += 1
                gagg["failed"] += bad
                gagg["prompt"] += p
                gagg["completion"] += c
            elif e.get("kind") == "runtime":
                s = float(e.get("seconds") or 0)
                run["total_s"] += s
                run["count"] += 1
                api = e.get("api") or "unknown"
                stage = e.get("stage") or "unknown"
                run["by_api"][api] = run["by_api"].get(api, 0.0) + s
                run["by_stage"][stage] = run["by_stage"].get(stage, 0.0) + s
    for agg in tok["by_step"].values():
        agg["total"] = agg["prompt"] + agg["completion"]
    for agg in tok["by_group"].values():
        agg["total"] = agg["prompt"] + agg["completion"]
    return offset, tok, run, n


def _combine_coverage(cov_dir, do_report=True):
    """合并 cov_data/ 下新增的 .coverage.* 数据文件，返回覆盖率总量。

    coverage API 合并（cov2.py 同款，避开 CLI --append 丢数据 bug）；
    已合并的原始文件删除，合并结果保存为 cov_data/.coverage 供 --source
    报告与后续叠加。零数据文件时返回 None。
    """
    import glob as glob_mod
    try:
        import coverage
    except ImportError:
        return None
    data_files = sorted(glob_mod.glob(os.path.join(cov_dir, ".coverage.*")))
    combined = os.path.join(cov_dir, ".coverage")
    if not data_files and not os.path.exists(combined):
        return None
    if data_files:
        cov = coverage.Coverage(data_file=combined)
        cov.combine(data_paths=data_files, strict=False)
        cov.save()
        for df in data_files:
            try:
                os.remove(df)
            except OSError:
                pass
    if not do_report:
        return None
    try:
        cov2 = coverage.Coverage(data_file=combined)
        cov2.load()
        # 公开 API：coverage json（cov2.py 同口径），从 totals 取精确数字
        live_json = os.path.join(cov_dir, "coverage_live.json")
        cov2.json_report(outfile=live_json)
        rep = json.load(open(live_json, encoding="utf-8"))
        totals = rep.get("totals") or {}
        return {"covered_lines": totals.get("covered_lines", 0),
                "num_statements": totals.get("num_statements", 0),
                "pct": round(totals.get("percent_covered", 0.0), 2),
                "files": len(rep.get("files") or {})}
    except Exception:
        return None


REPORT_EVERY_S = 300


def observe(dirname, interval=30, once=False, source=None):
    """观察者主循环：tail 事件 + 合并覆盖率 + 定期写 stats_live.json。"""
    events_path = os.path.join(dirname, "events.jsonl")
    # 生产布局：事件在 OUT/companion/、cov 在 OUT/cov（SF_COV_DIR），
    # 与独立基准模式的 dirname/cov_data 不同；仅当 --dir 指向
    # SF_COMPANION_DIR 本尊时才信任环境变量，测试零环境不受影响。
    comp_dir = os.environ.get("SF_COMPANION_DIR") or ""
    if comp_dir and os.path.realpath(dirname) == os.path.realpath(comp_dir):
        cov_dir = os.environ.get("SF_COV_DIR") or os.path.join(dirname, "cov_data")
    else:
        cov_dir = os.path.join(dirname, "cov_data")
    os.makedirs(dirname, exist_ok=True)
    os.makedirs(cov_dir, exist_ok=True)
    source = source or os.environ.get("SF_COV_SOURCE") or DEFAULT_SOURCE
    offset, n_events_total = 0, 0
    cpu_total = 0.0                         # 观察者自身耗时（单独记账，不算测试时间）
    ppid0 = os.getppid()                    # 驱动死亡 -> 观察者孤儿自退
    cov_sig = None                          # (原始数据文件数, 合并库 mtime)
    cov_cached = None                       # 空闲轮直接复用，不再 load+json 全量
    rep_at = 0.0                            # 上次全量报告时刻（节流用）
    while True:
        t0 = time.time()
        offset, tok, run, n = _tail_events(events_path, offset)
        n_events_total += n
        # 覆盖率合并只在数据变化时做：合并库随运行越滚越大，无变化轮
        # 重复 load+json_report 会烧掉数秒 CPU（每 interval 一次）
        try:
            sig = (len(glob.glob(os.path.join(cov_dir, ".coverage.*"))),
                   os.path.getmtime(os.path.join(cov_dir, ".coverage")))
        except OSError:
            sig = (0, None)
        if sig != cov_sig or cov_cached is None:
            # 合并+删源文件每轮照常（及时落盘不积攒）;全量 load+json_report
            # 在 torch 面 1500+ 文件时单轮数分钟,节流到 REPORT_EVERY_S
            due = time.time() - rep_at >= REPORT_EVERY_S
            cov_cached = _combine_coverage(cov_dir, do_report=due)
            if due:
                rep_at = time.time()
            cov_sig = sig
        cov = cov_cached
        if os.getppid() != ppid0:
            break                           # 驱动已退出，勿做孤儿常驻
        stats = {
            "tokens": tok,
            "runtime": {"total_s": round(run["total_s"], 1),
                        "count": run["count"],
                        "by_api": {k: round(v, 1) for k, v in
                                   sorted(run["by_api"].items(),
                                          key=lambda kv: -kv[1])},
                        "by_stage": {k: round(v, 1) for k, v in
                                     run["by_stage"].items()}},
            "coverage": cov,
            "events": n_events_total,
            # 上轮累计 + 本轮已耗时（tail/合并为主）；写盘的毫秒级零头
            # 计入下一轮。--once 单轮终态也能带上本轮真实开销。
            "companion_cpu_s": round(cpu_total + time.time() - t0, 3),
            "pid": os.getpid(),
            "updated_at": time.strftime("%F %T"),
        }
        tmp = os.path.join(dirname, "stats_live.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(dirname, "stats_live.json"))
        cpu_total += time.time() - t0       # 本轮全部开销，滚入下轮累计
        if once:
            break
        time.sleep(interval)


def spawn_observer(dirname, interval=30):
    """拉起伴随观察进程（daemon 化使用：父进程退出不遗留）。

    dirname 未启用（None/空串）返回 None；调用方持有返回的 Popen，
    结束时交给 finalize_observer()。
    """
    if not dirname:
        return None
    return subprocess.Popen(
        [sys.executable, os.path.abspath(__file__),
         "--dir", dirname, "--interval", str(interval)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def finalize_observer(proc, dirname, timeout=600):
    """停观察者并做终态聚合（--once），返回终态 stats（无则 None）。

    终态聚合在独立进程做完整一轮 tail+合并+快照，保证收尾数字落盘；
    主测试进程只付一次 subprocess 等待，不承担聚合开销。
    """
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    if not dirname:
        return None
    try:
        subprocess.run([sys.executable, os.path.abspath(__file__),
                        "--dir", dirname, "--once"],
                       capture_output=True, text=True, timeout=timeout)
    except Exception:
        pass
    try:
        with open(os.path.join(dirname, "stats_live.json"),
                  encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="模糊测试伴随监测进程")
    ap.add_argument("--dir", required=True, help="监测目录（events/cov_data/stats）")
    ap.add_argument("--interval", type=int, default=30, help="快照间隔秒")
    ap.add_argument("--once", action="store_true", help="聚合一次即退出（收尾用）")
    ap.add_argument("--source", default="", help="coverage --source 包路径")
    args = ap.parse_args()
    observe(args.dir, interval=args.interval, once=args.once,
            source=args.source or None)
