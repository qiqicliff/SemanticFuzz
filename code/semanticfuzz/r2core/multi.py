"""四个方法并行执行 + 同一终端 4 条进度条。

TitanFuzz / FreeFuzz / MirrorFuzz / DFuzz 同时启动（SF 不在内），每个方法一个
独立子进程、独立日志、独立伴随监控；父进程轮询各腿 `progress.json` /
`stats_live.json`，用 tqdm 在 position=0..3 同时刷新 4 条进度条。

安全：
  * 每个方法是独立进程组，父进程退出/低内存时整组终止；
  * 全局内存看门狗，MemAvailable 低于阈值连续两次即终止全部子任务；
  * 各腿仍保留自己的 MemGate/RSS/AS 上限。

用法：
    python r2.py multi --lib pytorch --tag full --fp16-titan
    python r2.py multi --lib pytorch --tag smoke --sample 10 --fp16-titan
    python r2.py multi --lib pytorch --tag full --dry-run
"""

import json
import os
import signal
import subprocess
import sys
import time

from . import config, util

DEFAULT_METHODS = ["titanfuzz", "freefuzz", "mirrorfuzz", "dfuzz"]
LABELS = {"titanfuzz": "TitanFuzz", "freefuzz": "FreeFuzz",
          "mirrorfuzz": "MirrorFuzz", "dfuzz": "DFuzz"}


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def _leg_dir(work, tag, method, lib):
    return os.path.join(work, tag, method, lib)


def _snapshot(work, tag, method, lib):
    d = _leg_dir(work, tag, method, lib)
    p = _read_json(os.path.join(d, "progress.json"))
    live = _read_json(os.path.join(d, "stats_live.json"))
    man = _read_json(os.path.join(d, "manifest.json"))
    res = _read_json(os.path.join(d, "result.json"))
    planned = (p.get("apis_planned") or man.get("apis_planned")
               or (len(load_list(os.path.join(d, "apis_planned.txt")))
                   if os.path.exists(os.path.join(d, "apis_planned.txt")) else 0))
    done = 0
    # 进度条按"实际要跑的 API"计（apis_total），done 只算成功/已处理；
    # no_seed/unsupported 放 postfix 的 skip，不要计进 done，否则会假 100%。
    total = p.get("apis_total")
    if not total:
        total = max(0, planned - p.get("apis_no_seed", 0)
                    - p.get("apis_unsupported", 0))
    total = total or planned
    if method == "dfuzz":
        if str(p.get("phase", "")).startswith("dfuzz_gen_programs"):
            total = p.get("apis_total") or total
            done = p.get("apis_done", 0)
        else:
            total = p.get("prompts_total") or planned
            done = p.get("prompts_done", 0)
    else:
        done = p.get("apis_done", 0)
        if not done:
            stages = p.get("stages") or {}
            if stages:
                if "generate" in stages:
                    done = stages["generate"].get("done", 0)
                else:
                    done = max((st.get("done", 0) for st in stages.values()),
                               default=0)
    if res:
        done = total or done
    phase = p.get("phase") or ("done" if res else "starting")
    tok = ((live.get("tokens") or {}).get("total") or 0)
    cov = p.get("coverage_pct")
    if cov is None:
        cov = (live.get("coverage") or {}).get("percent")
    samples = (p.get("programs_executed") or p.get("samples_done")
               or live.get("tested_samples") or 0)
    skip = (p.get("apis_no_seed", 0) + p.get("apis_unsupported", 0))
    return {"total": int(total or 0), "done": int(done or 0),
            "planned": int(planned or 0),
            "phase": phase, "tok": int(tok or 0), "skip": int(skip),
            "cov": cov, "samples": int(samples or 0), "result": res}


def load_list(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [x for x in f.read().splitlines() if x.strip()]
    except OSError:
        return []


def _method_sets(method, args, user_keys):
    """每方法的并行/显存参数；用户 --set 优先，不覆盖用户值。"""
    out = []

    def add(k, v):
        if k not in user_keys:
            out.append(f"{k}={v}")

    add("cov_workers", "2")
    add("mem_floor_mb", "24000")
    if method == "titanfuzz":
        if args.fp16_titan:
            add("titanfuzz_fp16", "1")
            add("titanfuzz_gpu_mem_mb_fp16", "4800")
            add("titanfuzz_ram_per_worker_mb", "8000")
    elif method == "freefuzz":
        add("freefuzz_workers", "4")
    elif method == "mirrorfuzz":
        add("mirrorfuzz_shards", "6")
    elif method == "dfuzz":
        add("dfuzz_shards", "6")
        add("dfuzz_llm_threads", "12")
    return out


def run(args):
    work = os.path.abspath(args.work or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
    tag = args.tag or "multi"
    lib = args.lib
    methods = [m.strip() for m in (args.methods or "").split(",") if m.strip()]
    if not methods:
        methods = list(DEFAULT_METHODS)
    user_sets = list(args.set or [])
    user_keys = {s.split("=", 1)[0] for s in user_sets if "=" in s}
    r2py = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "r2.py")
    log_dir = util.ensure_dir(os.path.join(work, "logs"))

    cmds = {}
    for m in methods:
        cmd = [sys.executable, r2py, "run", "--method", m, "--lib", lib,
               "--tag", tag, "--work", work]
        if args.sample:
            cmd += ["--sample", str(args.sample)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.apis_file:
            cmd += ["--apis-file", args.apis_file]
        for s in user_sets:
            cmd += ["--set", s]
        for s in _method_sets(m, args, user_keys):
            cmd += ["--set", s]
        if args.fresh:
            cmd.append("--fresh")
        cmds[m] = cmd

    if args.dry_run:
        for m in methods:
            print(f"[{LABELS.get(m, m)}] " + " ".join(cmds[m]))
        return 0

    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    bars = {}
    logs = {}
    procs = {}
    for m in methods:
        log_path = os.path.join(log_dir, f"multi_{tag}_{lib}_{m}.log")
        logs[m] = open(log_path, "w", encoding="utf-8", buffering=1)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        p = subprocess.Popen(cmds[m], cwd=os.path.dirname(r2py), env=env,
                             stdout=logs[m], stderr=subprocess.STDOUT,
                             start_new_session=True)
        procs[m] = p
        time.sleep(0.4)

    print(f"[multi] {len(methods)} 方法并行: {', '.join(methods)} | "
          f"lib={lib} tag={tag} work={work}", flush=True)
    for m, p in procs.items():
        print(f"[multi] {LABELS.get(m, m):<10} pid={p.pid} "
              f"log={logs[m].name}", flush=True)

    if tqdm:
        for i, m in enumerate(methods):
            bars[m] = tqdm(
                total=1, desc=f"{LABELS.get(m, m):<10}", position=i,
                dynamic_ncols=True, leave=True, file=sys.stderr,
                bar_format="{desc} {percentage:3.0f}%|{bar}| "
                           "{n_fmt}/{total_fmt} [{elapsed}<{remaining}] "
                           "{postfix}")

    t0 = time.time()
    low_mem = 0
    aborted = False
    try:
        while True:
            alive = [m for m, p in procs.items() if p.poll() is None]
            if not alive:
                break
            for m in methods:
                p = procs[m]
                s = _snapshot(work, tag, m, lib)
                total = s["total"] or 1
                done = max(0, min(s["done"], total))
                if p.poll() is not None and s["result"]:
                    done = total
                if m in bars:
                    b = bars[m]
                    b.total = total
                    b.n = done
                    cov = "-" if s["cov"] is None else f"{s['cov']:.2f}%"
                    b.set_postfix_str(
                        f"tok={s['tok']} cov={cov} samples={s['samples']} "
                        f"skip={s['skip']}/{s['planned']} {s['phase']}")
                    b.refresh()
            try:
                avail = util.mem_available_mb()
            except Exception:
                avail = 99999
            if avail < 8000:
                low_mem += 1
                if low_mem >= 2:
                    msg = (f"[multi] MemAvailable={avail:.0f}MB < 8000MB，"
                           f"终止全部子任务防止机器崩溃")
                    (tqdm.write if tqdm else print)(msg)
                    aborted = True
                    for p in procs.values():
                        if p.poll() is None:
                            try:
                                os.killpg(p.pid, signal.SIGTERM)
                            except OSError:
                                pass
                    time.sleep(10)
                    for p in procs.values():
                        if p.poll() is None:
                            try:
                                os.killpg(p.pid, signal.SIGKILL)
                            except OSError:
                                pass
                    break
            else:
                low_mem = 0
            time.sleep(2)
    finally:
        for m, p in procs.items():
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
        for m in methods:
            s = _snapshot(work, tag, m, lib)
            if m in bars:
                b = bars[m]
                if s["total"]:
                    b.total = s["total"]
                    b.n = s["total"] if s["result"] else b.n
                b.set_postfix_str(
                    f"tok={s['tok']} cov={s['cov']} "
                    f"samples={s['samples']} {s['phase']}")
                b.refresh()
                b.close()
            logs[m].close()

    elapsed = time.time() - t0
    summary = []
    for m in methods:
        p = procs[m]
        s = _snapshot(work, tag, m, lib)
        status = (s["result"] or {}).get("status") or (
            "aborted" if aborted else "unknown")
        summary.append((LABELS.get(m, m), p.returncode, status,
                        s["total"], s["done"], s["phase"]))
    print("\n[multi] ===== 汇总 =====", flush=True)
    for label, rc, status, total, done, phase in summary:
        print(f"[multi] {label:<10} rc={rc} status={status} "
              f"api={done}/{total} phase={phase}", flush=True)
    print(f"[multi] 总耗时 {elapsed/60:.1f}min; "
          f"日志: {log_dir}/multi_{tag}_*.log", flush=True)

    if not args.no_report:
        print("[multi] 生成汇总报告...", flush=True)
        try:
            subprocess.run([sys.executable, r2py, "report", "--work", work],
                           cwd=os.path.dirname(r2py), check=False)
        except Exception as e:
            print(f"[multi] report 失败: {e}", flush=True)

    bad = [s for s in summary if s[1] != 0 or s[2] not in
           ("completed", "partial")]
    return 1 if (bad or aborted) else 0
