#!/usr/bin/env python
"""r2 实验入口（统一对比实验编排）。

常用：
    # 冒烟（10 API，均匀抽样）
    python r2.py run --method sf --lib pytorch --sample 10 --tag smoke

    # 单方法单库全量
    python r2.py run --method mirrorfuzz --lib pytorch

    # 串型跑完某个库的全部方法
    python r2.py all --lib pytorch --tag full

    # 实时状态 / 汇总
    python r2.py status
    python r2.py report

设计：一次只跑一个方法；每腿独立目录、独立伴随监控、独立内存准入；
任何阶段失败/超时都可续跑（见 README）。
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback

R2_ROOT = os.path.dirname(os.path.abspath(__file__))
if R2_ROOT not in sys.path:
    sys.path.insert(0, R2_ROOT)

from r2core import config, proc, report, util          # noqa: E402
from r2core.progress import LiveProgress                # noqa: E402
from r2core import monitor as mon                      # noqa: E402
from r2core.util import fmt_secs, load_json, save_json  # noqa: E402
from r2methods import get_driver                        # noqa: E402
from r2methods.base import Leg                          # noqa: E402

NEED_MODULES = ("coverage", "psutil", "openai")


# ---------------------------------------------------------------------------
# 解释器自举：确保 coverage/psutil/openai 可用（默认 FreeFuzz env）
# ---------------------------------------------------------------------------
def _has_modules(mods=NEED_MODULES):
    for m in mods:
        try:
            __import__(m)
        except Exception:
            return False
    return True


def ensure_interpreter():
    if _has_modules():
        return
    py = util.which_python_with(NEED_MODULES)
    if not py:
        raise SystemExit(
            "找不到同时具备 coverage/psutil/openai 的 Python；"
            "请设置 R2_ORCH_PYTHON 指向可用解释器")
    if os.path.realpath(py) == os.path.realpath(sys.executable):
        raise SystemExit(f"当前解释器缺少 {NEED_MODULES} 且无法自举")
    print(f"[r2] 切换到编排解释器: {py}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = R2_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    os.execve(py, [py, os.path.abspath(__file__)] + sys.argv[1:], env)


# ---------------------------------------------------------------------------
# 单腿
# ---------------------------------------------------------------------------
def _selection_kwargs(args):
    return {"limit": args.limit, "sample": args.sample,
            "apis_file": args.apis_file}


def cmd_run(args):
    config.check_method_lib(args.method, args.lib)
    leg_dir = config.leg_dir(args.method, args.lib, args.work, args.tag)
    if args.fresh and os.path.exists(leg_dir):
        bak = f"{leg_dir}.bak.{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.move(leg_dir, bak)
        print(f"[r2] --fresh: 旧腿移到 {bak}")
    lock = proc.FileLock(os.path.join(leg_dir, ".lock"))
    if not lock.acquire():
        print(f"[r2] {leg_dir} 已有实验在跑（.lock），拒绝重复启动")
        return 42

    overrides = config.overrides_from_pairs(args.set)
    driver = None
    observer = None
    watcher = None
    pbar = None
    rc = 0
    try:
        cls = get_driver(args.method)
        driver = cls(args.method, args.lib, work_root=args.work,
                     overrides=overrides, tag=args.tag, **_selection_kwargs(args))
        leg = driver.leg
        pbar = LiveProgress(leg.dir, total=len(leg.planned_apis()),
                            desc=f"{leg.label}/{leg.lib}")
        leg.pbar = pbar
        pbar.begin_phase(f"{leg.label} run", len(leg.planned_apis()), "api")
        print(f"[r2] ===== {leg.label} / {leg.lib} / tag={leg.tag or '-'} =====")
        print(f"[r2] 目录: {leg.dir}")
        if args.mode:
            print(f"[r2] 注意: SF 模式由方法名决定 "
                  f"(当前 {config.method_info(args.method)['mode']})")
        observer = mon.spawn_observer(
            leg.dir,
            interval=int(leg.cfg("monitor_interval_s")),
            cov_parts=leg.cov_parts, cov_out=leg.cov_dir,
            source=leg.env["source"],
            log_path=os.path.join(leg.logs, "monitor.log"))
        watcher = proc.start_emergency_watcher(
            on_event=lambda kind, **kw: leg.monitor.event(kind, **kw))
        t0 = time.time()
        try:
            result = driver.run()
        except BaseException as e:
            traceback.print_exc()
            leg.log(f"[r2] 实验异常: {type(e).__name__}: {e}")
            result = leg.finish({
                "status": "failed",
                "error": f"{type(e).__name__}: {e}",
                "coverage_protocol": "见日志",
            })
            rc = 1
        finally:
            if watcher:
                watcher.stop()
            # driver 已在本腿末尾做过一次全量 coverage 报告时，收尾观察者
            # 只做合并（避免再花数十秒重复 json_report）
            do_report = not (
                isinstance(result, dict) and result.get("coverage")
                and os.path.exists(os.path.join(leg.cov_dir, "coverage.json")))
            stats = mon.finalize_observer(
                observer, leg.dir, cov_parts=leg.cov_parts,
                cov_out=leg.cov_dir, source=leg.env["source"],
                do_report=do_report)
            observer = None
            leg.log(f"[r2] 实验耗时 {fmt_secs(time.time() - t0)}")
            _merge_monitor_into_result(leg, stats)
            if pbar is not None:
                try:
                    pbar.close()
                except Exception:
                    pass
            leg.close()
        _print_summary(result)
    finally:
        if pbar is not None:
            try:
                pbar.close()
            except Exception:
                pass
        if observer is not None:
            try:
                mon.finalize_observer(observer, os.path.join(leg_dir),
                                      cov_parts=os.path.join(leg_dir, "cov_parts"),
                                      cov_out=os.path.join(leg_dir, "coverage"))
            except Exception:
                pass
        lock.release()
    return rc


def _merge_monitor_into_result(leg, stats):
    # coverage 时间序列表（即使 stats 缺失也生成：monitor 已落 jsonl）
    series = None
    try:
        series = mon.write_series_table(leg.dir)
    except Exception as e:
        print(f"[r2] coverage_series 生成失败: {e}")
    result = load_json(leg.result_path)
    if isinstance(result, dict) and series is not None:
        result["coverage_series"] = series
        if not stats:
            save_json(leg.result_path, result)
    if not stats:
        return
    save_json(os.path.join(leg.dir, "monitor_final.json"), stats)
    result = load_json(leg.result_path)
    if not isinstance(result, dict):
        return
    changed = bool(series is not None)
    if series is not None:
        result["coverage_series"] = series
    tok = stats.get("tokens") or {}
    cur = result.get("tokens")
    if tok.get("total") and (not isinstance(cur, dict)
                             or tok["total"] > (cur.get("total") or 0)):
        result["tokens"] = {k: tok.get(k, 0) for k in
                            ("calls", "prompt", "completion", "total",
                             "failed")}
        result["tokens"]["by_step"] = tok.get("by_step") or {}
        changed = True
    cov = stats.get("coverage")
    if not cov:
        import json as _json
        p = os.path.join(leg.cov_dir, "coverage.json")
        try:
            rep = _json.load(open(p, encoding="utf-8"))
            t = rep.get("totals") or {}
            cov = {"covered_lines": t.get("covered_lines", 0),
                   "num_statements": t.get("num_statements", 0),
                   "percent": round(float(t.get("percent_covered", 0.0)), 2),
                   "files": len(rep.get("files") or {})}
        except Exception:
            cov = None
    if cov and "coverage" in result and not cov.get("quick"):
        if (cov.get("covered_lines") or 0) > ((result.get("coverage") or {})
                                              .get("covered_lines") or 0):
            result["coverage"] = cov
            changed = True
    if changed:
        save_json(leg.result_path, result)


def _print_summary(result):
    cov = result.get("coverage") or {}
    tok = result.get("tokens")
    print("\n================ 腿结果 ================")
    print(f"方法/库     : {result.get('label')} / {result.get('lib')}")
    print(f"状态        : {result.get('status')}")
    print(f"程序数      : {result.get('programs', 0)}")
    print(f"API 严/宽   : {result.get('api_strict')} / {result.get('api_loose')}")
    if cov:
        print(f"覆盖率      : {cov.get('covered_lines')}/"
              f"{cov.get('num_statements')} = {cov.get('percent')}%")
    if isinstance(tok, dict):
        print(f"token       : {tok.get('calls', 0)} 次, "
              f"{tok.get('total', 0)}")
    else:
        print(f"token       : N/A")
    print(f"总耗时      : {fmt_secs(result.get('seconds'))}")
    print("========================================")


# ---------------------------------------------------------------------------
# 只重跑覆盖率回放
# ---------------------------------------------------------------------------
def cmd_coverage(args):
    config.check_method_lib(args.method, args.lib)
    overrides = config.overrides_from_pairs(args.set)
    leg = Leg(args.method, args.lib, work_root=args.work,
              overrides=overrides, tag=args.tag)
    from r2core.dataset import load_selection
    leg.apis = load_selection(leg.dir)
    if not leg.apis:
        raise SystemExit(f"腿目录没有 apis_planned.json: {leg.dir}")
    api_dirs = {}
    for api in leg.apis:
        d = os.path.join(leg.programs, api)
        if os.path.isdir(d):
            api_dirs[api] = [d]
    if not api_dirs:
        raise SystemExit(f"{leg.dir}/programs 下没有程序（SF 内联覆盖率请直接"
                         f"重跑 run 命令）")
    print(f"[coverage] {len(api_dirs)} API, rebuild_lists={args.rebuild}")
    t0 = time.time()
    summary, cov = leg.collect_coverage(api_dirs, rebuild=args.rebuild)
    seconds = round(time.time() - t0, 1)
    result = load_json(leg.result_path) or {}
    result.update({
        "coverage": cov,
        "api_strict": summary.get("api_strict"),
        "api_loose": summary.get("api_loose"),
        "categories": summary.get("totals"),
        "programs": summary.get("programs"),
        "status": result.get("status", "partial"),
    })
    timing = result.get("timing") or {}
    timing["coverage_seconds"] = seconds
    result["timing"] = timing
    if not result.get("method"):
        result.update({"method": args.method, "label": config.METHODS[args.method]["label"],
                       "lib": args.lib, "tag": args.tag, "dir": leg.dir,
                       "status": "partial"})
    save_json(leg.result_path, result)
    leg.close()
    print(f"[coverage] {seconds}s, {summary.get('api_strict')} API strict, "
          f"coverage={cov}")
    return 0


# ---------------------------------------------------------------------------
# 重建 coverage 时间序列表 / 图（代码升级后无需重跑实验）
# ---------------------------------------------------------------------------
def cmd_series(args):
    import glob as _glob
    work = args.work or config.WORK_ROOT
    n = 0
    for p in sorted(_glob.glob(os.path.join(work, "**", "result.json"),
                               recursive=True)):
        d = os.path.dirname(p)
        if not os.path.exists(os.path.join(d, "coverage_series.jsonl")):
            continue
        try:
            series = mon.write_series_table(d)
        except Exception as e:
            print(f"[series] {d}: {e}")
            continue
        r = load_json(p) or {}
        r["coverage_series"] = series
        save_json(p, r)
        n += 1
        print(f"[series] {os.path.relpath(d, work)}: {series.get('points')} 点"
              f" -> {os.path.basename(series.get('csv') or '-')}"
              f" / {os.path.basename(series.get('plot') or '-')}")
    print(f"[series] 重建 {n} 条腿")
    return 0


# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------
def cmd_status(args):
    work = args.work or config.WORK_ROOT
    paths = []
    now = time.time()
    for p in __import__("glob").glob(os.path.join(work, "**", "stats_live.json"),
                                     recursive=True):
        d = load_json(p) or {}
        if not d:
            continue
        prog = d.get("progress") or {}
        if not prog:
            continue
        leg_dir = os.path.dirname(p)
        res = load_json(os.path.join(leg_dir, "result.json")) or {}
        if (not getattr(args, "all", False)
                and res.get("status") == "completed"):
            continue
        mtime = 0.0
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            pass
        state = "running" if now - mtime < 300 else "stale"
        if res.get("status"):
            state = res["status"]
        paths.append((p, d, state, res))
    if not paths:
        print(f"[status] {work} 下没有运行中的实验（--all 可看全部）")
        return 0
    paths.sort(key=lambda x: x[0])
    print(f"{'方法':<14}{'库':<11}{'状态':<10}{'阶段':<22}{'进度':<24}"
          f"{'token':>11}{'覆盖率':>9}{'内存':>8}  更新")
    for p, d, state, res in paths:
        leg_dir = os.path.dirname(p)
        rel = os.path.relpath(leg_dir, work).split(os.sep)
        tag = "/".join(rel[:-2]) if len(rel) > 2 else "-"
        method = rel[-2] if len(rel) >= 2 else "?"
        lib = rel[-1] if rel else "?"
        prog = d.get("progress") or {}
        stages = prog.get("stages") or {}
        phase = prog.get("phase") or "?"
        # 取当前最关键阶段的 done 数
        parts = []
        for st in ("generate", "mutate", "mutages", "coverage"):
            if st in stages:
                parts.append(f"{st}:{stages[st].get('done', 0)}")
        if not parts:
            for st, c in list(stages.items())[:3]:
                parts.append(f"{st}:{c.get('done', 0)}")
        tok = (d.get("tokens") or {}).get("total", 0)
        cov = (d.get("coverage") or {}).get("percent")
        # 已完成的腿以 result.json 为准（stats_live 可能是旧版 quick 数值）
        if res.get("coverage"):
            cov = res["coverage"].get("percent")
        if isinstance(res.get("tokens"), dict):
            tok = res["tokens"].get("total", tok)
        avail = (d.get("mem") or {}).get("available_mb", 0) / 1024
        print(f"{method:<14}{lib:<11}{state[:9]:<10}"
              f"{(tag + '/' + str(phase))[:21]:<22}"
              f"{','.join(parts)[:23]:<24}{tok:>11}"
              f"{(str(cov) + '%') if cov is not None else '-':>9}"
              f"{avail:>7.0f}G  {d.get('updated_at', '')}")
    return 0


def cmd_report(args):
    report.write_report(args.work, args.out,
                        include_combos=getattr(args, "include_combos", False))
    return 0


# ---------------------------------------------------------------------------
# 串型跑多方法
# ---------------------------------------------------------------------------
def cmd_all(args):
    ensure_interpreter()
    work = args.work or config.WORK_ROOT
    libs = config.LIBS if args.lib == "all" else [args.lib]
    if args.methods == "all":
        methods = ["titanfuzz", "freefuzz", "mirrorfuzz", "dfuzz", "sf"]
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    log_dir = util.ensure_dir(os.path.join(work, "logs"))
    failures = []
    for lib in libs:
        for method in methods:
            info = config.method_info(method)
            if lib not in info["libs"]:
                print(f"[all] skip {method}/{lib}（方法不支持该库）")
                continue
            # 跳过已完成的腿
            leg_dir = config.leg_dir(method, lib, work, args.tag)
            res = load_json(os.path.join(leg_dir, "result.json")) or {}
            if (not args.force) and res.get("status") == "completed":
                print(f"[all] skip {method}/{lib}（已完成）")
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "run",
                   "--method", method, "--lib", lib,
                   "--work", work, "--tag", args.tag]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if args.sample:
                cmd += ["--sample", str(args.sample)]
            for kv in args.set or []:
                cmd += ["--set", kv]
            log_path = os.path.join(log_dir,
                                    f"lane_{args.tag or 'default'}_{method}_{lib}.log")
            print(f"\n[all] >>> {method}/{lib}  日志: {log_path}", flush=True)
            t0 = time.time()
            r = proc.run(cmd, cwd=R2_ROOT, log_path=log_path,
                         timeout=args.leg_timeout, rss_cap_mb=0,
                         mem_floor_mb=int(config.get("mem_floor_mb")),
                         label=f"lane/{method}/{lib}")
            print(f"[all] <<< {method}/{lib} rc={r.rc} "
                  f"{fmt_secs(time.time() - t0)}", flush=True)
            if r.rc != 0:
                failures.append((method, lib, r.rc))
    report.write_report(work, args.out)
    if failures:
        print(f"\n[all] 有 {len(failures)} 条腿非零退出: {failures}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 资源/并发规划预览
# ---------------------------------------------------------------------------
def cmd_resources(args):
    from r2core import resources
    ov = config.overrides_from_pairs(args.set)
    print("== 当前资源 ==")
    print(f"MemAvailable: {util.mem_available_mb():.0f} MB "
          f"(预算 80% = {resources.mem_budget_mb():.0f} MB), "
          f"CPU={resources.cpu_count()}")
    print(resources.gpu_summary())
    print("\n== 自动并发规划 ==")
    for name, fn in (("titanfuzz", resources.titanfuzz_plan),
                     ("freefuzz", resources.freefuzz_plan),
                     ("mirrorfuzz", lambda o: (resources.mirrorfuzz_plan(o)[0],
                                               resources.mirrorfuzz_plan(o)[1])),
                     ("dfuzz", lambda o: (resources.dfuzz_plan(o)[0],
                                          resources.dfuzz_plan(o)[1])),
                     ("coverage", lambda o: (resources.cov_workers_plan(o)[0],
                                             resources.cov_workers_plan(o)[1])),
                     ("sf", resources.sf_plan)):
        try:
            r = fn(ov)
            print(f"- {r[-1]}")
        except Exception as e:
            print(f"- {name}: 规划失败 {e}")
    print("\n可用 --set 覆盖，例如 --set titanfuzz_gpus=0,3 "
          "--set freefuzz_workers=8")
    return 0


# ---------------------------------------------------------------------------
# 环境自检
# ---------------------------------------------------------------------------
def cmd_probe(args):
    print("== r2 环境自检 ==")
    print(f"编排 Python: {sys.executable}")
    print(f"R2_ROOT    : {R2_ROOT}")
    print(f"WORK_ROOT  : {args.work or config.WORK_ROOT}")
    ok = True
    for lib in config.LIBS:
        e = config.ENVS[lib]
        exists = os.path.exists(e["python"])
        src = os.path.exists(e["source"])
        print(f"[env] {lib:<11} python={'OK' if exists else 'MISSING'} "
              f"source={'OK' if src else 'MISSING'}")
        ok = ok and exists and src
    for name, t in config.TOOLS.items():
        key = "home" if name == "titanfuzz" else "src"
        print(f"[tool] {name:<11} {'OK' if os.path.exists(t[key]) else 'MISSING'}"
              f"  ({t['python']})")
    for lib, p in config.DATASETS.items():
        n = util.count_lines(p) if os.path.exists(p) else 0
        print(f"[data] {lib:<11} {n} APIs  {p}")
    print(f"[llm] {config.LLM['model']} @ {config.LLM['base_url']} "
          f"temperature={config.LLM['temperature']}")
    try:
        from openai import OpenAI
        cli = OpenAI(api_key=config.LLM["api_key"],
                     base_url=config.LLM["base_url"], timeout=15,
                     max_retries=0)
        r = cli.chat.completions.create(
            model=config.LLM["model"],
            messages=[{"role": "user", "content": "reply OK"}],
            temperature=0, max_tokens=8)
        print(f"[llm] 探活 -> {r.choices[0].message.content!r}")
    except Exception as e:
        ok = False
        print(f"[llm] 探活失败: {type(e).__name__}: {e}")
    print(f"\n[probe] {'OK' if ok else '有问题'}")
    return 0 if ok else 1


def cmd_multi(args):
    from r2core import multi, llm_proxy
    if int(config.get("llm_proxy_enabled", {}) or 0):
        llm_proxy.ensure_running(args.work)
    return multi.run(args)


# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="r2 方法对比实验")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--work", default=None, help="工作根目录")
        p.add_argument("--tag", default="", help="实验批次标记（子目录）")

    def add_selection(p):
        g = p.add_mutually_exclusive_group()
        g.add_argument("--limit", type=int, default=None,
                       help="数据集前 N 个 API")
        g.add_argument("--sample", type=int, default=None,
                       help="按步长均匀抽样 N 个 API")
        g.add_argument("--apis-file", default=None, help="显式 API 清单")

    p = sub.add_parser("run", help="运行一条实验腿")
    add_common(p)
    add_selection(p)
    p.add_argument("--method", required=True, choices=list(config.METHODS))
    p.add_argument("--lib", required=True, choices=config.LIBS)
    p.add_argument("--set", action="append", default=[],
                   help="覆盖参数 key=value（可多次）")
    p.add_argument("--fresh", action="store_true",
                   help="把已有腿目录改名备份后重新开始")
    p.add_argument("--mode", default=None, help=argparse.SUPPRESS)

    p = sub.add_parser("coverage", help="只重跑覆盖率回放")
    add_common(p)
    p.add_argument("--method", required=True, choices=list(config.METHODS))
    p.add_argument("--lib", required=True, choices=config.LIBS)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--rebuild", action="store_true",
                   help="重建程序清单（程序集合变化时用）")

    p = sub.add_parser("series", help="重建 coverage 时间序列表/图")
    add_common(p)

    p = sub.add_parser("multi", help="4 方法并行（Titan/Free/Mirror/DFuzz）")
    add_common(p)
    add_selection(p)
    p.add_argument("--lib", default="pytorch", choices=config.LIBS)
    p.add_argument("--methods",
                   default="titanfuzz,freefuzz,mirrorfuzz,dfuzz")
    p.add_argument("--fp16-titan", action="store_true",
                   help="TitanFuzz 用 fp16 提速档（非原配置）")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("status", help="查看实时进度")
    add_common(p)
    p.add_argument("--all", action="store_true", help="包含已完成/历史腿")

    p = sub.add_parser("report", help="汇总对比表")
    add_common(p)
    p.add_argument("--out", default=None)
    p.add_argument("--include-combos", action="store_true",
                   help="把 SF 语义组合统计（无覆盖率）也列入表")

    p = sub.add_parser("all", help="串型跑多个方法/库")
    add_common(p)
    add_selection(p)
    p.add_argument("--lib", default="all",
                   help="all 或 pytorch/tensorflow/oneflow")
    p.add_argument("--methods", default="all",
                   help="all 或逗号分隔的方法名")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--force", action="store_true",
                   help="已完成腿也重跑")
    p.add_argument("--leg-timeout", type=int, default=72 * 3600)
    p.add_argument("--out", default=None)

    p = sub.add_parser("resources", help="查看当前资源与自动并发规划")
    add_common(p)
    p.add_argument("--set", action="append", default=[])

    p = sub.add_parser("probe", help="环境自检 + LLM 探活")
    add_common(p)
    return ap


def main():
    args = build_parser().parse_args()
    if args.cmd in ("run", "coverage", "all", "probe"):
        ensure_interpreter()
    handlers = {"run": cmd_run, "coverage": cmd_coverage,
                "status": cmd_status, "report": cmd_report,
                "all": cmd_all, "probe": cmd_probe, "series": cmd_series,
                "resources": cmd_resources, "multi": cmd_multi}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
