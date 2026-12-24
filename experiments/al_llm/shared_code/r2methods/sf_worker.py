#!/usr/bin/env python
"""SF 流水线 worker（必须在目标库环境里运行）。

由 r2methods/sf.py 以子进程方式拉起；本文件只负责"把一个库的 SF 五阶段
流水线跑完并可续跑"，不做实验编排。与 exp/scripts/run_sf.py 的区别：

  * 断点粒度到 API/阶段：state.json 记录每 API 每阶段状态；SF 各阶段自身
    也按 api 追加 jsonl，重启自动跳过已完成记录；
  * 执行阶段接 r2 心跳文件：驱动按心跳停滞强杀重启（防 C 层 / 线程池僵死）；
  * 覆盖率在变异执行时同步采集，但先 import 框架再开始计量（与基线回放
    同口径），见 r2core/sf_cov_wrapper.py；
  * token/运行时事件写 r2 的 events.jsonl，由伴随监控统一聚合。

用法（内部）：
    <lib env python> -m r2methods.sf_worker \
        --leg <leg_dir> --lib pytorch --mode full --method sf
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

R2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if R2_ROOT not in sys.path:
    sys.path.insert(0, R2_ROOT)

from r2core import config                                  # noqa: E402
from r2core.monitor import Monitor                          # noqa: E402
from r2core.state import LegState                           # noqa: E402
from r2core.util import (append_jsonl, ensure_dir, iter_jsonl, load_json,  # noqa: E402
                         read_lines, now_str, save_json)

ARGS = None
LEG = LIB = MODE = METHOD = None
STATE = None
MON = None
SOURCE = None
PLANNED = []
SFCFG = None
CURRENT_STAGE = [""]
_HEARTBEAT_LAST = [None]
POISON_APIS = set()          # LLM_abl：毒 API 名集合（生成阶段直接跳过）


# ---------------------------------------------------------------------------
# 环境准备（必须在 import SF 模块之前）
# ---------------------------------------------------------------------------
def prepare_env():
    ov = json.loads(os.environ.get("R2_OVERRIDES_JSON") or "{}")
    os.environ["SF_FUZZ_PYTHON"] = sys.executable
    os.environ["SF_COMPANION_DIR"] = LEG
    os.environ["SF_COV_DIR"] = os.path.join(LEG, "cov_parts")
    os.environ["SF_COV_SOURCE"] = SOURCE
    os.environ["SF_COV_INCSAVE"] = "1"
    os.environ["SF_FUZZ_WORKERS"] = str(config.get("sf_mut_workers", ov))
    os.environ["SF_FUZZ_TIMEOUT"] = str(config.get("sf_fuzz_timeout_s", ov))
    os.environ["SF_CHILD_AS_GB"] = str(config.get("child_as_gb", ov))
    os.environ["SF_FUNC_MUTATE"] = str(int(config.get("sf_func_mutate", ov)))
    os.environ["SF_GEN_VARIANTS"] = str(int(config.get("sf_gen_variants", ov) or 3))
    os.environ["SF_BATCH_DIRS"] = str(int(config.get("sf_batch_dirs", ov) or 8))
    os.environ["SF_LIB_HINT"] = LIB
    os.environ["SF_MIRROR_MUTATE"] = str(int(config.get("sf_mirror_mutate", ov) or 0))
    os.environ["SF_MIRROR_WORKERS"] = str(int(config.get("sf_mirror_workers", ov) or 8))
    os.environ["SF_CTX_MUTATE"] = str(int(config.get("sf_ctx_mutate", ov) or 1))
    os.environ["SF_FUNC2"] = str(int(config.get("sf_func2", ov) or 1))
    os.environ["SF_FUNC2_WORKERS"] = str(int(config.get("sf_func2_workers", ov) or 8))
    os.environ["SF_FUNC_MAX"] = str(int(config.get("sf_func_max", ov) or 8))
    os.environ["SF_PARAM_CAP"] = str(int(config.get("sf_param_cap", ov) or 16))
    # SF3：AST 边界变异白名单 / 成功门控 / 文件名前缀（默认全开，
    # 见 src/ast_targets.py；置 0 可退回 round-1 行为）
    os.environ["SF_AST"] = str(int(config.get("sf_ast", ov)))
    os.environ["SF_AST_WHITELIST"] = str(int(config.get("sf_ast_whitelist", ov)))
    os.environ["SF_AST_AFTER_SUCCESS"] = str(int(config.get("sf_ast_after_success", ov)))
    os.environ["SF_AST_FILE_PREFIX"] = str(config.get("sf_ast_file_prefix", ov) or "")
    # SF-Direct 分叉开关（1 = SF 主腿完成后同 leg 内分叉：生成去掉重组
    # 语义单元的 direct 种子 + 同变异 + 独立覆盖率 cov_parts_direct）
    os.environ["SF_DIRECT_FORK"] = str(int(config.get("sf_direct_fork", ov)))
    # 参数守卫信息源（extract.jsonl）：filter_targs 需要
    os.environ["SF_PARAM_INFO"] = os.path.join(LEG, "extract.jsonl")
    os.environ["SF_GUARD_STATS"] = os.path.join(LEG, "guard_stats.json")
    threads = int(config.get("sf_child_threads", ov) or 0)
    if threads > 0:
        os.environ["SF_CHILD_THREADS"] = str(threads)
    # LLM_abl：执行级毒化目录清单（反复僵死/超时/OOM 的目录直接 poison_skip）
    _epf = config.get("sf_exec_poison_file", ov)
    if _epf:
        os.environ["SF_EXEC_POISON_FILE"] = str(_epf)
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    return ov


def _stage_signature():
    """当前阶段的"进展指纹"：输出文件大小/条目数/mtime。

    心跳只在指纹变化时更新 —— 驱动侧按心跳停滞判死，因此"进程活着但
    某个 LLM 调用/融合执行卡住"也能被重启（重启后按已完成记录续跑）。
    """
    stage = CURRENT_STAGE[0]
    files = {
        "help": [os.path.join(LEG, "help.jsonl")],
        "extract": [os.path.join(LEG, "extract.jsonl")],
        "decompose": [os.path.join(LEG, "decompose.jsonl")],
        "combos": [os.path.join(LEG, "combos.jsonl")],
        "partition": [os.path.join(LEG, "partition.jsonl")],
        "generate": [os.path.join(LEG, "seeds")],
        "direct_generate": [os.path.join(LEG, "seeds")],
        "llm_generate": [os.path.join(LEG, "seeds")],
        "execute": [os.path.join(LEG, "fuzz_results"),
                   os.path.join(LEG, f"mutated_codes_{LIB}")],
        "mutate": [os.path.join(LEG, "fuzz_results"),
                   os.path.join(LEG, f"mutated_codes_{LIB}")],
        "direct_fork": [os.path.join(LEG, "fuzz_results"),
                        os.path.join(LEG, f"mutated_codes_{LIB}"),
                        os.path.join(LEG, "cov_parts_direct"),
                        os.path.join(LEG, "coverage_direct")],
    }.get(stage, [])
    sig = [stage]
    for p in files:
        try:
            if os.path.isfile(p):
                sig.append((p, os.path.getsize(p)))
            elif os.path.isdir(p):
                entries = os.listdir(p)
                sig.append((p, len(entries)))
                if entries:
                    sig.append(round(max(os.path.getmtime(
                        os.path.join(p, e)) for e in entries), 1))
        except OSError:
            pass
    return tuple(sig)


def _touch(path):
    try:
        with open(path, "a"):
            pass
        os.utime(path, None)
    except OSError:
        pass


def heartbeat_thread(path, stop_evt, interval=15):
    _touch(path)                       # 启动即有一条心跳，避免误杀

    def _loop():
        while not stop_evt.wait(interval):
            sig = _stage_signature()
            if sig != _HEARTBEAT_LAST[0]:
                _HEARTBEAT_LAST[0] = sig
                _touch(path)
    t = threading.Thread(target=_loop, daemon=True, name="sf-heartbeat")
    t.start()
    return t


# ---------------------------------------------------------------------------
# 阶段进度（tqdm / 监控用的 progress.json，10s 刷新）
# ---------------------------------------------------------------------------
def _stage_counts(stage):
    """返回 (samples_done, apis_done)。samples=执行的测试样本/记录数。"""
    try:
        if stage in ("help", "extract", "decompose", "combos", "partition"):
            p = os.path.join(LEG, f"{stage}.jsonl")
            n = 0
            if os.path.exists(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    n = sum(1 for _ in f)
            return n, n
        if stage in ("generate", "direct_generate", "llm_generate"):
            d = os.path.join(LEG, "seeds")
            n = 0
            if os.path.isdir(d):
                for e in os.scandir(d):
                    if e.is_dir() and any(
                            x.endswith(".py") for x in os.listdir(e.path)):
                        n += 1
            return n, n
        if stage == "mutate":
            fz = os.path.join(LEG, "fuzz_results")
            n = 0
            for cat in ("success", "exception", "runerror", "runcrash",
                        "timeout"):
                p = os.path.join(fz, f"{cat}.txt")
                if os.path.exists(p):
                    with open(p, encoding="utf-8", errors="replace") as f:
                        n += sum(1 for _ in f)
            return n, None
        if stage == "execute":
            fz = os.path.join(LEG, "fuzz_results")
            n = 0
            for cat in ("success", "exception", "runerror", "runcrash",
                        "timeout"):
                p = os.path.join(fz, f"{cat}.txt")
                if os.path.exists(p):
                    with open(p, encoding="utf-8", errors="replace") as f:
                        n += sum(1 for _ in f)
            return n, None
    except OSError:
        pass
    return 0, None


def _write_progress_now(stage):
    try:
        samples, apis = _stage_counts(stage)
        comp = STATE.compact()
        save_json(os.path.join(LEG, "progress.json"), {
            "method": METHOD, "lib": LIB, "phase": stage,
            "apis_planned": len(PLANNED),
            "apis_done": apis, "samples_done": samples,
            "stages": comp["stages"], "globals": comp["globals"],
            "counters": comp["counters"], "updated_at": now_str(),
            "pid": os.getpid(),
        })
    except Exception:
        pass


def _progress_ticker(stage, stop_evt, interval=10):
    _write_progress_now(stage)

    def _loop():
        while not stop_evt.wait(interval):
            _write_progress_now(stage)
    t = threading.Thread(target=_loop, daemon=True, name=f"sf-prog-{stage}")
    t.start()
    return t


# ---------------------------------------------------------------------------
# 阶段注册
# ---------------------------------------------------------------------------
def run_stage(name, fn):
    if STATE.global_done(name):
        print(f"[stage] {name} 已完成，跳过", flush=True)
        return STATE.global_rec(name)
    t0 = time.time()
    CURRENT_STAGE[0] = name
    _HEARTBEAT_LAST[0] = _stage_signature()
    print(f"\n===== [SF {LIB}/{MODE}] {name} start =====", flush=True)
    MON.event("stage", stage=name, status="start")
    stop_evt = threading.Event()
    _progress_ticker(name, stop_evt)
    try:
        info = fn() or {}
    except Exception as e:
        stop_evt.set()
        secs = round(time.time() - t0, 1)
        tb = traceback.format_exc()
        print(f"[stage] {name} 失败: {e}\n{tb}", file=sys.stderr, flush=True)
        STATE.mark_global(name, "failed", seconds=secs,
                          error=f"{type(e).__name__}: {e}")
        STATE.flush()
        MON.event("stage", stage=name, status="failed", seconds=secs,
                  error=str(e)[:300])
        raise
    stop_evt.set()
    secs = round(time.time() - t0, 1)
    info = dict(info)
    info.pop("seconds", None)          # 避免与下面的 seconds 重复
    STATE.mark_global(name, "done", seconds=secs, **info)
    ev = dict(info)
    ev["seconds"] = secs
    ev["status"] = "done"
    ev["stage"] = name
    MON.event("stage", **ev)
    MON.runtime(name, secs)
    STATE.flush()                     # 阶段边界强制落盘（崩溃后续跑依据）
    print(f"===== [stage] {name} done {secs}s {info} =====", flush=True)
    return STATE.global_rec(name)


def _api_records(path):
    out = {}
    for rec in iter_jsonl(path):
        name = rec.get("api_name")
        if name:
            out[name] = rec
    return out


def _api_deadline(timeout_s, label):
    """给单 API 的 LLM 处理加硬上限（daemon 线程 + join 超时）。

    SF 自身的 chat_json 有 180s/次 × 4 次重试，遇到"某些文档让后端长输出"
    时单 API 可占用十几分钟，阻塞整个 stage（其它 API 已完成也无法收尾）。
    这里在 stage 层加一层总时限：超时返回 None（该 API 本次记失败），
    其余 API 继续；daemon 线程不阻止进程退出。
    """
    def deco(fn):
        def wrapper(*a, **kw):
            box = {}

            def _run():
                try:
                    box["r"] = fn(*a, **kw)
                except BaseException as e:      # noqa: BLE001
                    box["e"] = e
            t = threading.Thread(target=_run, daemon=True,
                                 name=f"sf-api-{label}")
            t.start()
            t.join(timeout_s)
            if t.is_alive():
                print(f"[deadline] {label} 单 API 超过 {timeout_s}s，记失败继续",
                      flush=True)
                MON.event("note", msg="api_deadline",
                          stage=label, timeout_s=timeout_s)
                return None
            if "e" in box:
                raise box["e"]
            return box.get("r")
        return wrapper
    return deco


def _patch_api_deadlines():
    import step2_extract
    import step3_decompose
    timeout = int(config.get("sf_api_timeout_s",
                             json.loads(os.environ.get("R2_OVERRIDES_JSON")
                                        or "{}")))
    if not getattr(step2_extract, "_R2_DEADLINE", False):
        step2_extract.extract_one = _api_deadline(timeout, "step2_extract")(
            step2_extract.extract_one)
        step2_extract._R2_DEADLINE = True
    if not getattr(step3_decompose, "_R2_DEADLINE", False):
        step3_decompose.decompose_one = _api_deadline(timeout, "step3_decompose")(
            step3_decompose.decompose_one)
        step3_decompose._R2_DEADLINE = True


def _mark_from(path, stage, ok_fn):
    recs = _api_records(path)
    for api in PLANNED:
        rec = recs.get(api)
        if rec is not None and ok_fn(rec):
            STATE.mark_api(api, stage, "done")
        else:
            STATE.mark_api(api, stage, "failed",
                           reason="no_result" if rec is None else "empty")
    STATE.flush()


# ---------------------------------------------------------------------------
# 各阶段
# ---------------------------------------------------------------------------
def stage_help():
    import step1_help
    step1_help.collect_help(LIB)
    _mark_from(os.path.join(LEG, "help.jsonl"), "help",
               lambda r: bool((r.get("help_msg") or "").strip()))
    n = len(_api_records(os.path.join(LEG, "help.jsonl")))
    return {"records": n}


def stage_extract():
    import step2_extract
    step2_extract.extract_all(LIB)

    def _nonempty(r):
        sem = r.get("semantics") or {}
        return bool(sem.get("definition") or sem.get("syntax_constraint")
                    or sem.get("param") or sem.get("functionality")
                    or sem.get("example"))
    _mark_from(os.path.join(LEG, "extract.jsonl"), "extract", _nonempty)
    return {"records": len(_api_records(os.path.join(LEG, "extract.jsonl")))}


def stage_decompose():
    import step3_decompose
    step3_decompose.decompose_all(LIB)
    _mark_from(os.path.join(LEG, "decompose.jsonl"), "decompose",
               lambda r: bool(r.get("param") is not None))
    return {"records": len(_api_records(os.path.join(LEG, "decompose.jsonl")))}


def stage_combos():
    import run as run_mod
    run_mod.run_combos(LIB)
    recs = _api_records(os.path.join(LEG, "combos.jsonl"))
    full = [int(r.get("full_count") or 0) for r in recs.values()]
    valid = [int(r.get("valid_count") or 0) for r in recs.values()]
    stats = {
        "apis": len(recs),
        "full_sum": sum(full),
        "valid_sum": sum(valid),
        "full_dist": _dist(full),
        "valid_dist": _dist(valid),
        "mean_full": round(sum(full) / len(full), 2) if full else 0,
        "mean_valid": round(sum(valid) / len(valid), 2) if valid else 0,
    }
    save_json(os.path.join(LEG, "combos_stats.json"), stats)
    for api in PLANNED:
        STATE.mark_api(api, "combos",
                       "done" if api in recs else "failed")
    STATE.flush()
    return stats


def _dist(values):
    if not values:
        return {}
    s = sorted(values)
    def pct(p):
        return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]
    return {"min": s[0], "p25": pct(0.25), "median": pct(0.5),
            "p75": pct(0.75), "max": s[-1]}


def stage_partition():
    import partition
    partition.build_partitions(LIB, None, True)
    recs = _api_records(os.path.join(LEG, "partition.jsonl"))
    for api in PLANNED:
        r = recs.get(api)
        if r is not None and r.get("param_partitions"):
            STATE.mark_api(api, "partition", "done")
        else:
            STATE.mark_api(api, "partition", "failed")
    STATE.flush()
    n_parts = sum(len(r.get("param_partitions") or []) for r in recs.values())
    return {"records": len(recs), "partitions": n_parts}


def stage_generate():
    import generate
    seeds_dir = os.path.join(LEG, "seeds")
    ensure_dir(seeds_dir)
    generate.RESULT_DIR = seeds_dir
    generate.STATUS_FILE = os.path.join(seeds_dir, "fuzz_status.json")
    generate.generate_all(LIB)
    n = 0
    for api in PLANNED:
        d = os.path.join(seeds_dir, api)
        files = [f for f in os.listdir(d)] if os.path.isdir(d) else []
        n_api = sum(1 for f in files if f.endswith(".py"))
        if n_api:
            STATE.mark_api(api, "generate", "done", files=n_api)
            n += n_api
        else:
            STATE.mark_api(api, "generate", "failed")
    STATE.flush()
    return {"seed_files": n}


# ---------------------------------------------------------------------------
# 变异 + 融合执行（含覆盖率）
# ---------------------------------------------------------------------------
def _fused_done(out_dir):
    """目录是否已完整执行：fused_results.jsonl 覆盖全部 case 序号。
    用 max(case)+1 判定（而非行数）：jsonl 为追加式，断点重跑会重复写行，
    行数会超过变体数而误判/漏判。"""
    if not os.path.exists(os.path.join(out_dir, "__fused__.py")):
        return False
    rp = os.path.join(out_dir, "fused_results.jsonl")
    if not os.path.exists(rp):
        return False
    n_var = sum(1 for fn in os.listdir(out_dir)
                if fn.endswith(".py") and fn != "__fused__.py")
    if n_var == 0:
        return False
    mx = -1
    for line in open(rp, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            ci = json.loads(line).get("case")
        except Exception:
            continue
        if isinstance(ci, int) and ci > mx:
            mx = ci
    return mx + 1 >= n_var


def _install_measured_one_run():
    """把 fused_fuzz 的子进程执行换成 r2 的覆盖率包装器（import 也计入）。"""
    import fused_fuzz
    if getattr(fused_fuzz, "_R2_PATCHED", False):
        return
    orig = fused_fuzz._one_run

    def _one_run_measured(fused, start=None, n=None, cap_mult=1,
                          progress_files=None):
        holder = {"proc": None}

        def _kill():
            p = holder["proc"]
            if p is None:
                return
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

        cap = fused_fuzz.subprocess_cap() * max(1, int(cap_mult))
        killed = False
        out_f = err_f = None
        try:
            out_f = tempfile.TemporaryFile(mode="w+")
            err_f = tempfile.TemporaryFile(mode="w+")
            cov_dir = os.path.join(LEG, "cov_parts")
            ensure_dir(cov_dir)
            data_file = os.path.join(
                cov_dir,
                f".coverage.sf.{os.getpid()}.{int(time.time() * 1000)}."
                f"{threading.get_ident()}")
            wrapper = os.path.join(R2_ROOT, "r2core", "sf_cov_wrapper.py")
            base = [sys.executable, wrapper, "--lib", LIB,
                    "--source", SOURCE, "--data-file", data_file, "--"]
            argvb = base + [fused] + ([] if start is None else [str(start), str(n)])
            argv = fused_fuzz._wrap_as_limit(argvb)
            proc = subprocess.Popen(
                argv, stdout=out_f, stderr=err_f, text=True,
                env=SFCFG.child_thread_env() if SFCFG else dict(os.environ),
                start_new_session=True)
            holder["proc"] = proc
            try:
                rc, killed = fused_fuzz._wait_progress_aware(
                    proc, cap, progress_files, _kill)
            except Exception:
                _kill()
                try:
                    proc.wait(timeout=60)
                except Exception:
                    pass
                rc = proc.returncode
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            try:
                err_f.seek(0)
                err = err_f.read()[-800:]
            except Exception:
                err = ""
            return rc, killed, err
        except Exception as e:
            import traceback as _tb
            print(f"[r2cov] 融合子进程启动/等待失败: {e!r}\n"
                  f"{_tb.format_exc()}", flush=True)
            return -9, True, repr(e)
        finally:
            fused_fuzz.touch_progress()
            for f in (out_f, err_f):
                try:
                    if f is not None:
                        f.close()
                except Exception:
                    pass

    fused_fuzz._one_run = _one_run_measured
    fused_fuzz._R2_PATCHED = True
    print("[mutate] 已启用 r2 覆盖率包装器（框架 import 计入）", flush=True)


def _setup_fuzz_dirs():
    from global_config import global_config
    import mutation_utils
    global_config.lib_name = LIB
    fuzz_res = os.path.join(LEG, "fuzz_results")
    ensure_dir(fuzz_res)
    global_config.fuzz_result = fuzz_res
    global_config.output_dir = os.path.join(LEG, f"mutated_codes_{LIB}")
    # 必须同步模块级冻结常量（import 时取值的旧值）：mutate_and_save 经
    # fuzz_api.dump_data / submit_fused 用它定位分类结果文件。漏了会把
    # success/exception/… 写到 global_config 初始化时冻结的旧路径。
    mutation_utils.RESULT_DIR = fuzz_res
    import fuzz_api
    for _m in (fuzz_api,):
        if hasattr(_m, "RESULT_DIR"):
            _m.RESULT_DIR = fuzz_res
    return fuzz_res


def _co_pool_for_lib(lib):
    """func2 的协同 API 名池（按库）。

    仅 pytorch/tensorflow 有现成协同池；其它库（如 oneflow）直接返回空池——
    不能走 co_api_exists（它会 importlib 拉入第三方框架进 worker 进程，
    TF import 会建 ~170 线程并与既有线程池死锁，OF 腿实测 30 分钟级僵死）。
    """
    if lib not in ("pytorch", "tensorflow"):
        return []
    import func_mutator
    if lib == "tensorflow":
        _co_all = (
            "tf.matmul", "tf.add", "tf.subtract", "tf.multiply",
            "tf.divide", "tf.nn.relu", "tf.nn.softmax",
            "tf.nn.sigmoid", "tf.sigmoid", "tanh", "tf.exp",
            "tf.log", "tf.sqrt", "tf.abs", "tf.clip_by_value",
            "tf.cast", "tf.reshape", "tf.transpose", "tf.gather",
            "tf.gather_nd", "tf.scatter_nd", "tf.reduce_sum",
            "tf.reduce_mean", "tf.stack", "tf.unstack", "tf.concat",
            "tf.where", "tf.expand_dims", "tf.squeeze", "tf.tile",
            "tf.pad", "tf.split", "tf.argsort", "tf.argmin",
            "tf.argmax", "tf.top_k", "tf.bucketize", "tf.searchsorted",
            "tf.linalg.norm", "tf.linalg.inv", "tf.linalg.det",
            "tf.linalg.svd", "tf.linalg.pinv", "tf.linalg.eigh",
            "tf.linalg.lstsq", "tf.sin", "tf.cos", "tf.Variable",
            "tf.constant", "tf.zeros", "tf.ones", "tf.range",
            "tf.linspace", "tf.random.normal", "tf.random.uniform",
            "tf.random.shuffle", "tf.random.categorical",
            "tf.assign", "tf.no_gradient", "tf.gradients",
            "tf.function", "tf.identity", "tf.add_n", "tf.maximum",
            "tf.minimum", "tf.sign", "tf.negative", "tf.pow",
            "tf.square", "tf.cumsum", "tf.cumprod", "tf.one_hot",
            "tf.sequence_mask", "tf.fill", "tf.meshgrid",
            "tf.invert_permutation", "tf.roll", "tf.reverse",
            "tf.flip", "tf.einsum", "tf.math.count_nonzero",
            "tf.math.unsorted_segment_sum", "tf.log1p", "tf.erf",
            "tf.softplus", "tf.nn.log_softmax", "tf.nn.leaky_relu",
            "tf.nn.bias_add", "tf.nn.conv2d", "tf.nn.max_pool",
            "tf.nn.avg_pool", "tf.nn.l2_normalize",
            "tf.train.Checkpoint", "tf.saved_model.save",
            "tf.saved_model.load", "tf.train.Adam",
            "tf.keras.optimizers.Adam", "tf.strided_slice",
            "tf.accumulate_n", "tf.Variable.assign",
        )
    else:
        _co_all = (
            "torch.relu", "torch.nn.functional.relu", "torch.tanh",
            "torch.sigmoid", "torch.softmax",
            "torch.nn.functional.softmax", "torch.clamp", "torch.exp",
            "torch.log", "torch.transpose", "torch.reshape",
            "torch.flatten", "torch.permute", "torch.cat",
            "torch.stack", "torch.chunk", "torch.split", "torch.where",
            "torch.cumsum", "torch.argsort", "torch.topk", "torch.norm",
            "torch.linalg.norm", "torch.save", "torch.load",
            "torch.no_grad", "torch.enable_grad",
            "torch.autograd.backward", "torch.autograd.grad",
            "torch.compile", "torch.inference_mode", "torch.float16",
            "torch.bfloat16", "torch.double", "torch.complex64",
            "torch.int64", "torch.float64", "torch.zeros", "torch.ones",
            "torch.matmul", "torch.bmm", "torch.add", "torch.sub",
            "torch.mul", "torch.div", "torch.min", "torch.max",
            "torch.median", "torch.mean", "torch.sum", "torch.prod",
            "torch.scatter", "torch.gather", "torch.index_select",
            "torch.masked_fill", "torch.bucketize", "torch.searchsorted",
            "torch.fft.fft", "torch.fft.ifft", "torch.linalg.svd",
            "torch.linalg.eig", "torch.fft.fftn",
            "torch.optim.SGD", "torch.optim.Adam", "torch.nn.Module",
            "torch.nn.utils.clip_grad_norm_", "torch.autograd.gradcheck",
            "torch.jit.script", "torch.sparse_coo_tensor",
            "torch.sparse_csr_tensor", "torch.nn.init.kaiming_uniform_",
            "torch.nn.init.xavier_uniform_",
            "torch.utils.checkpoint.checkpoint", "torch.amp.autocast",
        )
    return [a for a in _co_all if func_mutator.co_api_exists(a, lib)]


def _materialize_functional(mut_root, seed_of, dirkey_of,
                            dir_suffix="__c0"):
    """功能变体物化（SF 主路径与 SF-Direct 分叉共用）。

    mirror（LLM 边界/类型/形状）+ fctx（确定性功能上下文）+ func2
    （LLM 功能场景），变体写入 mut_root 下各 c0 目录并提交 fused 执行。
    幂等（已物化目录跳过）；SF_MIRROR_MUTATE / SF_CTX_MUTATE / SF_FUNC2
    分别控制。dir_suffix 为 API 变体目录后缀（SF 主路径 "__c0"，
    SF-Direct 分叉 "__c0_direct"）。
    """
    import fused_fuzz
    import re as _re
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from global_config import global_config
    fuzz_res = global_config.fuzz_result
    _mw = int(os.environ.get("SF_MIRROR_WORKERS", "8") or 8)

    # ---- Mirror 风格变异（第三维度）：以"原始种子程序"为输入物化
    # m_boundary/m_type/m_shape（LLM 并行），逐目录即时 submit_fused。
    # 必须用 seeds 目录的原始种子作输入——变体目录里的 __fused__.py 是
    # 数千参数变体融合的巨型文件，喂给 LLM 会导致 JSON 截断/解析必败。----
    if os.environ.get("SF_MIRROR_MUTATE", "1") == "1":
        import mirror_mutator
        _untestable = _re.compile(
            r"quantiz|sparse|distribut|tpu|nvidia|mps|xpu|qat|pt2e|onnx|"
            r"_dynamo|profiler|autograd\.function|jit\b|^torch\.ao\.|"
            r"^torch\.(onnx|fx|jit|export|package|distributed)|"
            r"^tf\.keras_applications|^tf\.experimental|"
            r"^tf\.(mslice|prober|profiler|summary|dbg|debugging|dtensor|tensorrt)", _re.I)
        _m_todo = []
        # 2026-11-19：mirror 毒化台账。连续 2 轮物化为 0 的目录（LLM 网关
        # 降级期 JSON 反复失败、或变体被校验滤空）不再重烧 LLM——
        # 它物化不出东西，重试只是烧钱。状态持久化，跨 worker 重启生效。
        _mp_path = os.path.join(LEG, "logs", "mirror_poison.json")
        _mp = {}
        if os.path.exists(_mp_path):
            try:
                _mp = json.load(open(_mp_path, encoding="utf-8"))
            except Exception:
                _mp = {}
        for api in sorted(seed_of):
            if _untestable.search(api):
                continue
            seed_file = seed_of[api]
            if not os.path.exists(seed_file):
                continue
            d = os.path.join(mut_root, f"{api.replace('.', '_')}{dir_suffix}")
            ensure_dir(d)
            if _mp.get(os.path.basename(d), 0) >= 2:
                continue
            if any(fn.startswith("m_") for fn in os.listdir(d)):
                continue
            with open(seed_file, encoding="utf-8", errors="replace") as f:
                code = f.read()
            _m_todo.append((f"{api.replace('.', '_')}{dir_suffix}", api, d,
                            code))
        print(f"[mirror] Mirror 变异开始（待物化 {len(_m_todo)} 目录）",
              flush=True)
        n_m = 0
        with ThreadPoolExecutor(max_workers=_mw) as _mx:
            _mfuts = {_mx.submit(mirror_mutator.mirror_mutate_api,
                                 api, code, d, fuzz_res, framework=LIB): name
                      for name, api, d, code in _m_todo}
            for _f in as_completed(_mfuts):
                name = _mfuts[_f]
                try:
                    n_m += _f.result() or 0
                except Exception as e:
                    print(f"[mirror] {name} 失败: {type(e).__name__}: {e}",
                          flush=True)
            print(f"[mirror] Mirror 变异完成: 物化 {n_m} 个变体", flush=True)
        # 物化为 0 的目录累计失败次数（下轮仍为 0 且计数达 2 → 跳过）
        for _name, _api, _d, _code in _m_todo:
            if not any(fn.startswith("m_") for fn in os.listdir(_d)):
                _mp[os.path.basename(_d)] = _mp.get(os.path.basename(_d), 0) + 1
        try:
            with open(_mp_path, "w", encoding="utf-8") as _fp:
                json.dump(_mp, _fp)
        except Exception:
            pass
        fused_fuzz.wait_all()

    # ---- 确定性功能上下文变异（fctx）+ LLM 功能变异 v2（func2）。----
    _ctx_on = os.environ.get("SF_CTX_MUTATE", "1") == "1"
    _f2_on = os.environ.get("SF_FUNC2", "1") == "1"
    if not (_ctx_on or _f2_on):
        return
    _untestable2 = _re.compile(
        r"quantiz|nvidia|mps|xpu|qat|pt2e|onnx|"
        r"_dynamo|profiler|autograd\.function|jit\b|^torch\.ao\.|"
        r"^torch\.(onnx|fx|jit|export|package|distributed)|"
        r"^tf\.keras_applications|^tf\.experimental|"
        r"^tf\.(mslice|prober|profiler|summary|dbg|debugging|dtensor|tensorrt)", _re.I)
    _todo2 = []
    for name in sorted(os.listdir(mut_root)):
        d = os.path.join(mut_root, name)
        if not os.path.isdir(d) or not name.endswith(dir_suffix):
            continue
        api = dirkey_of.get(name) or name.rsplit("__", 1)[0].replace("_", ".")
        if _untestable2.search(api):
            continue
        seed_file = seed_of.get(api)
        if not seed_file or not os.path.exists(seed_file):
            seed_file = os.path.join(d, "0_seed.py")
        if not os.path.exists(seed_file):
            continue
        try:
            code = open(seed_file, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        _todo2.append((api, d, code))
    print(f"[fctx/func2] 待物化 {len(_todo2)} 个 c0 目录", flush=True)
    if _ctx_on:
        import fctx_mutator
        n_fctx = 0
        for api, d, code in _todo2:
            try:
                n_fctx += fctx_mutator.fctx_mutate_api(
                    api, code, d, fuzz_res, lib=LIB) or 0
            except Exception as e:
                print(f"[fctx] {api} 失败: {e}", flush=True)
        print(f"[fctx] 完成: 物化 {n_fctx} 个变体", flush=True)
    if _f2_on:
        import func_mutator
        # S_f 场景接地（extract.jsonl semantics.functionality）
        _scens = {}
        _ep = os.path.join(LEG, "extract.jsonl")
        if os.path.exists(_ep):
            import ablate as _ablate
            _drop = _ablate.ablate_units()
            for _rec in iter_jsonl(_ep):
                _api2 = _rec.get("api_name")
                if not _api2:
                    continue
                _sem = _rec.get("semantics") or {}
                _fl = _sem.get("functionality") or []
                _scs = []
                for _it in _fl:
                    _s = _it.get("scenario") if isinstance(_it, dict) else str(_it)
                    if _s:
                        _scs.append(str(_s))
                if _scs:
                    if "f" in _drop:
                        continue
                    _scens[_api2] = _scs[:8]
        _co_pool = _co_pool_for_lib(LIB)
        _fw = int(os.environ.get("SF_FUNC2_WORKERS", "8") or 8)
        _f2fn = getattr(func_mutator, "func_mutate_api_v3",
                        None) or func_mutator.func_mutate_api_v2
        # 2026-11-18 灵活舍弃策略：毒化 API 跨重启续效 + 注入 API 词表
        # （oneflow 的 co_api 校验从"恒 False"改为 extract.jsonl 词表）。
        _poison_path = os.path.join(LEG, "logs", "poisoned_apis.json")
        func_mutator.load_poison(_poison_path)
        _vocab_apis = set()
        if os.path.exists(_ep):
            for _rec in iter_jsonl(_ep):
                _a2 = _rec.get("api_name")
                if _a2:
                    _vocab_apis.add(_a2)
        if _co_pool:
            _vocab_apis |= set(_co_pool)
        func_mutator.set_api_vocab(LIB, _vocab_apis)
        _f2todo = [(a2, d2, c2) for a2, d2, c2 in _todo2
                   if not func_mutator.is_poisoned(a2)]
        if len(_f2todo) < len(_todo2):
            print(f"[func2] 跳过 {len(_todo2) - len(_f2todo)} 个毒化 API",
                  flush=True)
        n_f2 = 0
        with ThreadPoolExecutor(max_workers=_fw) as _x2:
            _futs = {_x2.submit(_f2fn,
                                api, code, d, fuzz_res,
                                scenarios=_scens.get(api),
                                co_pool=_co_pool, lib=LIB): api
                     for api, d, code in _f2todo}
            for _f in as_completed(_futs):
                api = _futs[_f]
                try:
                    n_f2 += _f.result() or 0
                except Exception as e:
                    func_mutator.mark_llm_fail(api)
                    print(f"[func2] {api} 失败: {e}", flush=True)
        func_mutator.dump_poison(_poison_path)
        print(f"[func2] 完成: 物化 {n_f2} 个变体", flush=True)
    fused_fuzz.wait_all()


def stage_mutate():
    import fused_fuzz
    import main as fuzz_main
    from mutation_counter import MutationCounter
    from mutation_utils import mutate_and_save  # noqa: F401

    fuzz_res = _setup_fuzz_dirs()
    MutationCounter.get_instance().reset()
    if os.environ.get("SF_COV_DIR"):
        _install_measured_one_run()
    stall = int(config.get("sf_stall_timeout_s",
                           json.loads(os.environ.get("R2_OVERRIDES_JSON") or "{}")))
    fused_fuzz.start_progress_watchdog(threshold=stall, interval=60)

    seeds_dir = os.path.join(LEG, "seeds")
    mut_root = os.path.join(LEG, f"mutated_codes_{LIB}")
    ensure_dir(mut_root)
    dir_map = {}
    n_bad = 0
    api_keys = {}
    t0 = time.time()

    # 原始种子索引（walk 供 apiFuzz 循环与 mirror 变异共用）
    # 只处理本腿计划内的 API（预置种子腿可能带多余种子目录；冒烟小 n 同理）
    _planned_set = set(PLANNED)
    walk = []
    for base, dirs, fns in os.walk(seeds_dir):
        dirs.sort()
        api = os.path.basename(base)
        if api not in _planned_set:
            continue
        for j, fn in enumerate(sorted(fns)):
            if fn.endswith(".py"):
                walk.append((base, api, j, fn))
    # 语义去重：同 API 目录下 AST 同构的种子（实测 ~16% 为旧版 X_0.py 与
    # 新版 X_0_v0.py 逐字节同构）只保留首个，其余不再建变体目录/执行——
    # 同构种子零边际覆盖却各占一整份变异+执行预算。SF_SEED_DEDUP=0 关闭。
    if os.environ.get("SF_SEED_DEDUP", "1") != "0":
        try:
            import sys as _sys
            import semantic_dedup as _sd
            _seen_by_api = {}
            _n_drop = 0
            _kept = []
            for base, api, j, fn in walk:
                try:
                    _code = open(os.path.join(base, fn), encoding="utf-8",
                                 errors="replace").read()
                    _sk = _sd.ast_key(_code)
                    if _sk is None:
                        # 不可解析：用内容特征（前缀+长度）作稳定键，
                        # 不用 id()（对象回收后可能撞地址导致误判同构）。
                        _sk = ("raw", _code[:512], len(_code))
                except Exception:
                    _sk = None
                if _sk is None:
                    _kept.append((base, api, j, fn))   # 读失败：保守不跳过
                    continue
                _m = _seen_by_api.setdefault(api, set())
                if _sk in _m:
                    _n_drop += 1
                    continue
                _m.add(_sk)
                _kept.append((base, api, j, fn))
            if _n_drop:
                print(f"[mutate] 语义去重: 跳过 {_n_drop}/{len(walk)} 个同构种子",
                      flush=True)
            walk = _kept
        except Exception as e:
            print(f"[mutate] 种子去重失败（不阻断）: {e}", flush=True)
    seed_of = {}
    for base, api, j, fn in walk:
        seed_of.setdefault(api, os.path.join(base, fn))
    dirkey_of = {f"{api.replace('.', '_')}__c0": api for api in seed_of}

    # SF3 AST-last 前置：在 mirror/fctx/func2 物化（并触发首批 submit_fused）
    # 之前，先把每个种子的 0_seed.py 拷进各自 c 目录。这样：
    #   * 种子从首批 fused 起就在 case 0（0_seed 排序恒最前），后续物化
    #     功能/AST 变体只把 case 序号往后追加，不改既有序号（断点续跑不错配）；
    #   * 种子本身被执行、被计入覆盖，且"种子运行成功"门控读的是种子自己的
    #     结果，而非某个功能变体的结果。
    # 幂等：已存在则跳过（断点续跑）。
    import shutil as _shutil_seed
    for base, api, j, fn in walk:
        key = f"{api}__c{j}".replace(".", "_")
        _out = os.path.join(mut_root, key)
        ensure_dir(_out)
        _sc = os.path.join(_out, "0_seed.py")
        if not os.path.exists(_sc):
            try:
                _shutil_seed.copy(os.path.join(base, fn), _sc)
            except OSError as _e:
                print(f"[mutate] 种子拷贝失败 {os.path.join(base, fn)}: {_e}",
                      flush=True)

    # 功能变体物化（mirror/fctx/func2）：与 SF-Direct 分叉共用，
    # 见 _materialize_functional（幂等；按环境变量开关）。
    _materialize_functional(mut_root, seed_of, dirkey_of,
                            dir_suffix="__c0")

    # ------------------------------------------------------------------
    # SF3 顺序（用户裁定）：
    #   Phase A: 组合种子(0_seed.py) + 功能变体（mirror/fctx/func2 已在
    #            上方物化）→ 提交 fused 执行并等待完成（0_seed 恒为 case 0，
    #            最先执行）。
    #   Phase B: 仅对"运行正常"（fused_results.jsonl 中 case 0 为
    #            success）的种子，最后物化 AST 边界变体（白名单 = 输入点
    #            API + 目标 API 参数，见 src/ast_targets.py），文件名带
    #            zz 前缀、排在全部现有文件之后 → 再次提交 fused（增量：
    #            已完成 case 跳过，只跑新增 zz 变体）。
    #   失败种子不生成 AST 变体（省样本预算）。
    #   SF_AST_AFTER_SUCCESS=0 去掉成功门控；SF_AST_WHITELIST=0 退回
    #   round-1 黑名单；SF_AST_FILE_PREFIX 默认 "zz"。
    # ------------------------------------------------------------------
    from concurrent.futures import ThreadPoolExecutor, as_completed as _ac
    _mw_seed = int(config.get("sf_mut_seed_workers") or 8)
    _ast_on = os.environ.get("SF_AST", "1") != "0"
    _ast_gate = os.environ.get("SF_AST_AFTER_SUCCESS", "1") != "0"
    _ast_prefix = os.environ.get("SF_AST_FILE_PREFIX", "zz") or ""

    def _prepare_seed(item):
        base, api, j, fn = item
        path = os.path.join(base, fn)
        api_key = f"{api}__c{j}"
        key = api_key.replace(".", "_")
        with _dirmap_lock:
            dir_map[key] = api
            api_keys.setdefault(api, []).append(key)
        out_dir = os.path.join(mut_root, key)
        if _fused_done(out_dir):
            return
        ensure_dir(out_dir)
        seed_copy = os.path.join(out_dir, "0_seed.py")
        if not os.path.exists(seed_copy):
            import shutil
            shutil.copy(path, seed_copy)
        fused_fuzz.submit_fused(out_dir, fuzz_res)

    _dirmap_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=_mw_seed) as _sx:
        _sfuts = [_sx.submit(_prepare_seed, it) for it in walk]
        for _f in _ac(_sfuts):
            try:
                _f.result()
            except Exception:
                pass
    fused_fuzz.wait_all()   # Phase A 完成：种子 + 功能变体

    def _seed_success(out_dir):
        """种子（0_seed.py，排序恒为 case 0）是否运行成功。"""
        rp = os.path.join(out_dir, "fused_results.jsonl")
        if not os.path.exists(rp):
            return False
        st = None
        for line in open(rp, encoding="utf-8", errors="ignore"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("case") == 0:
                st = d.get("status")
        return st == "success"

    def _ast_pass(item):
        base, api, j, fn = item
        key = f"{api}__c{j}".replace(".", "_")
        out_dir = os.path.join(mut_root, key)
        if not os.path.isdir(out_dir):
            return
        try:
            if _ast_gate and not _seed_success(out_dir):
                return    # SF3 门控：种子未正常运行 → 不做 AST 变异
            # 幂等：AST 变体已物化（断点续跑）则只补提交，不重新生成
            if _ast_prefix and any(
                    f.startswith(_ast_prefix) and f.endswith(".py")
                    for f in os.listdir(out_dir)):
                fused_fuzz.submit_fused(out_dir, fuzz_res)
                return
            code = open(os.path.join(base, fn), encoding="utf-8").read()
            fuzz_main.apiFuzz(f"{api}__c{j}", code, LEG)
        except SyntaxError as e:
            print(f"[mutate] 坏种子跳过 {os.path.join(base, fn)}: {e}",
                  flush=True)
        except Exception as e:
            print(f"[mutate] 种子 AST 处理失败跳过 {os.path.join(base, fn)}: "
                  f"{type(e).__name__}: {e}", flush=True)

    if _ast_on:
        with ThreadPoolExecutor(max_workers=_mw_seed) as _sx2:
            _afuts = [_sx2.submit(_ast_pass, it) for it in walk]
            for _f in _ac(_afuts):
                try:
                    _f.result()
                except Exception:
                    pass
        fused_fuzz.wait_all()   # Phase B 完成：AST 边界变体（增量执行）
    else:
        print("[mutate] SF_AST=0：整段跳过 AST 边界变异（不生成 zz 变体）",
              flush=True)

    # 兜底：从未执行（无 __fused__.py）的变体目录补提交
    for name in sorted(os.listdir(mut_root)):
        d = os.path.join(mut_root, name)
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, "__fused__.py")):
            fused_fuzz.submit_fused(d, fuzz_res)
    fused_fuzz.wait_all()

    # 批量执行路径只写 fused_results.jsonl：统一从 jsonl 重建分类 .txt
    try:
        _sync_fuzz_categories(fuzz_res, mut_root)
    except Exception as _e:
        print(f"[mutate] 分类汇总失败（不影响主流程）: {_e}", flush=True)

    fused_fuzz.stop_progress_watchdog()

    save_json(os.path.join(LEG, "dir_map.json"), dir_map)

    n_done_apis = 0
    for api in PLANNED:
        keys = api_keys.get(api, [])
        if not keys:
            STATE.mark_api(api, "mutate", "failed", reason="no_seed")
            continue
        done = sum(1 for k in keys if _fused_done(os.path.join(mut_root, k)))
        if done == len(keys):
            STATE.mark_api(api, "mutate", "done", dirs=done)
            n_done_apis += 1
        else:
            STATE.mark_api(api, "mutate", "failed",
                           reason=f"{done}/{len(keys)} fused done")
    STATE.flush()

    n_mutants = 0
    for base, _, fns in os.walk(mut_root):
        n_mutants += sum(1 for fn in fns
                         if fn.endswith(".py") and fn != "__fused__.py")
    results = {}
    for cat in ("success", "runerror", "runcrash", "timeout", "exception"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        results[cat] = sum(1 for _ in open(p, encoding="utf-8")) \
            if os.path.exists(p) else 0
    STATE.set_counter("variants", n_mutants)
    return {"mutants": n_mutants, "apis_done": n_done_apis,
            "bad_seeds": n_bad, "results": results,
            "seconds": round(time.time() - t0, 1)}


def _sync_fuzz_categories(fuzz_res, mut_root, exclude_suffix=None):
    """以各目录 fused_results.jsonl 为唯一事实源，重写分类文件
    fuzz_results/{cat}.txt（RQ1 口径：一行 `绝对路径{tag}`）。

    批量执行路径（SF_BATCH_DIRS>1，run_batch）只写 fused_results.jsonl、
    不追加分类记录；本函数在阶段收尾时统一重建，整文件覆盖、幂等。
    每目录每 case 取 jsonl 中最后一次记录（断点续跑时最新状态为准）。
    exclude_suffix：跳过目录名以该后缀结尾的目录（SF-Direct 分叉目录
    *_direct 不进 SF 主腿的 result.json 口径，由 SF-Direct 腿单独汇总）。
    """
    import json as _json
    per_cat = {}
    n_cases = 0
    for name in sorted(os.listdir(mut_root)):
        d = os.path.join(mut_root, name)
        if not os.path.isdir(d):
            continue
        if exclude_suffix and name.endswith(exclude_suffix):
            continue
        rj = os.path.join(d, "fused_results.jsonl")
        if not os.path.exists(rj):
            continue
        try:
            paths = sorted(p for p in os.listdir(d)
                           if p.endswith(".py") and p != "__fused__.py")
        except OSError:
            continue
        final = {}
        with open(rj, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = _json.loads(line)
                except Exception:
                    continue
                ci = rec.get("case")
                if isinstance(ci, int):
                    final[ci] = (rec.get("status", "exception"),
                                 str(rec.get("detail", "")))
        for ci, (status, detail) in final.items():
            if ci < 0 or ci >= len(paths):
                continue
            n_cases += 1
            tag = {"success": "Success",
                   "timeout": "Timeout"}.get(status, detail)
            line = (f"{os.path.abspath(os.path.join(d, paths[ci]))}{{{tag}}}"
                    .replace("\r", " ").replace("\n", "\\n"))
            per_cat.setdefault(status, []).append(line)
    for cat in ("success", "exception", "runerror", "runcrash", "timeout"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        with open(p, "w", encoding="utf-8") as f:
            for line in per_cat.get(cat, []):
                f.write(line + "\n")
    return n_cases


# ---------------------------------------------------------------------------
# LLM_abl GLM 直生客户端（2026-11-19）：智谱公开端点（Anthropic 协议）
#   * 请求带 thinking:{type:disabled}（该端点当前忽略此参数、模型会轻量思考，
#     仅取 text 块，thinking 占用输出预算）；
#   * max_tokens 受控（默认 4096；thinking 吃满无 text 时 2x 预算重试）；
#   * 429 限流指数退避；每请求独立连接 + 线程级硬截止（防网关/上游挂死）。
# ---------------------------------------------------------------------------
GLM_URL = "https://open.bigmodel.cn/api/anthropic/v1/messages"
GLM_TOKEN = "d1e499c4106e4df9bcd4a76b144646cc.8wGsZGxSCHYQxQ98"
GLM_MODEL = "glm-5.3-flash"
# 输出预算：LLM_ABL_MAX_TOKENS 显式覆盖；否则按后端各取上限
# （gpt/ds41 支持大输出 → 一次批量生成更多程序，减少调用次数/墙钟；
#   glm 端点上限较低，保持 4096）
_ENV_MAX_TOKENS = int(os.environ.get("LLM_ABL_MAX_TOKENS", "0") or 0)
BACKEND_MAX_TOKENS = {"gpt": 16384, "glm": 4096, "ds41": 16384,
                      "deepseek": 4096, "dsv4": 8192, "alglm": 8192}
GLM_MAX_TOKENS = _ENV_MAX_TOKENS or 4096     # 兼容旧引用（glm/默认）

# al_llm 消融（2026-12-23, paper/ecoop27/.config/claude.md）：
#   dsv4  = deepseek-4-flash-0731 @ 192.168.131.35:30001/claude/（Anthropic 协议）
#   alglm = glm-5.3-flash @ https://share-codex.top（OpenAI 兼容协议）
DSV4_AL_URL = os.environ.get(
    "AL_LLM_DSV4_URL", "http://192.168.131.35:30001/claude/v1/messages")
DSV4_AL_KEY = os.environ.get(
    "AL_LLM_DSV4_KEY",
    "sk-pOkvlnO3f7F5eW8_dt0AxQ-qigvMJXfCt5n_RkVjF--X9N1vkhxLrdlAG2M")
DSV4_AL_MODEL = os.environ.get("AL_LLM_DSV4_MODEL", "deepseek-v4-flash-0731")
ALGLM_URL = os.environ.get(
    "AL_LLM_GLM_URL", "https://share-codex.top/v1/responses")
ALGLM_KEY = os.environ.get(
    "AL_LLM_GLM_KEY",
    "sk-9ee5958f9372257587df714f04fa1eb8f14c5e0227bc89fe8cbac5aea555e097")
ALGLM_MODEL = os.environ.get("AL_LLM_GLM_MODEL", "glm-5.3-flash")


def _max_tokens_for_backend():
    return _ENV_MAX_TOKENS or BACKEND_MAX_TOKENS.get(BACKEND, 4096)
# deepseek-v4-flash（2026-11-19 后端恢复；OpenAI 协议，非思考默认）
DSV_URL = os.environ.get("LLM_ABL_URL",
                        "http://192.168.131.35:30001/v1/chat/completions")
DSV_KEY = os.environ.get(
    "LLM_ABL_KEY",
    "sk-M3mn6yRCnTkFPHx_5AR6nG0mRE-EB5JK2-QoLt3cQnNzRIhh6AADDJGh7yI")
DSV_MODEL = "deepseek-v4-flash-0731"
# gpt-6-sol（2026-11-20：coderapi.vip，带浏览器 UA 才能过 Cloudflare；
# 网关对 gpt-6-sol 恒有 ~500B 短思考，reasoning_effort=low 最小）
GPT_URL = "https://coderapi.vip/v1/chat/completions"
GPT_KEY = "sk-RcwDWqMKxAJ4DWiYeFjbPtylgfmdMjkIWWcIydBY7JUP73N8"
GPT_MODEL = "gpt-6-sol"
GPT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
# deepseek-4.1-flash-1017（2026-11-20 小规模消融）：DeepSeek 公开 Anthropic
# 兼容端点；该端点支持模型名 deepseek-flash（v4 非思考档），thinking:disabled
# 生效（实测只返回 text 块；不传 thinking 时思考会吃满输出预算）。
DS41_URL = os.environ.get("LLM_ABL_DS41_URL",
                          "https://api.deepseek.com/anthropic/v1/messages")
DS41_KEY = os.environ.get(
    "LLM_ABL_DS41_KEY", "sk-eaf59a2d10e04680b57abfea43bb95de")
DS41_MODEL = os.environ.get("LLM_ABL_DS41_MODEL", "deepseek-flash")
BACKEND = os.environ.get("LLM_ABL_BACKEND", "deepseek")  # deepseek|glm|gpt|ds41|dsv4|alglm
_GEN_DISPATCH = {"deepseek": "deepseek", "glm": "glm", "gpt": "gpt",
                 "ds41": "ds41", "dsv4": "dsv4", "alglm": "alglm"}
# 小规模消融：保留每次生成的完整提示词/原始回复/逐调用用量
# （默认关闭，保持既有全量跑行为不变；run_ablation.py 会置 1）
_KEEP_LLM_IO = os.environ.get("SF_LLM_KEEP_PROMPTS", "0") == "1"
_IO_LOCK = threading.Lock()


def _gpt_chat(prompt, max_tokens=None, timeout=180, retries=2,
              temperature=0.0):
    """gpt-6-sol（reasoning_effort=low，非思考近档，token 受控）代码生成调用。
    返回 (text, prompt_tokens, completion_tokens, n_calls, seconds)。"""
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget):
            body = {"model": GPT_MODEL, "max_tokens": _b,
                    "reasoning_effort": "none", "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(
                GPT_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + GPT_KEY,
                         "User-Agent": GPT_UA})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["r"] = json.load(resp)
            except Exception as e:      # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=_call, daemon=True, name="gpt-abl")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += int(u.get("prompt_tokens", 0) or 0)
            c_tok += int(u.get("completion_tokens", 0) or 0)
            txt = d.get("choices", [{}])[0].get("message", {}).get("content", "")
            if txt and txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = "no_text(reasoning 占满预算)"
            continue
        e = box.get("e")
        if getattr(e, "code", None) == 429:
            time.sleep(min(30, 5 * (2 ** attempt)))
            last = "429 限流"
            continue
        last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    print(f"[llm_abl] {GPT_MODEL} 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _dsv4_chat(prompt, max_tokens=None, timeout=180, retries=2,
               temperature=0.0):
    """deepseek-v4-flash（非思考）测试代码生成调用，返回 (text, p_tok,
    c_tok, n_calls, seconds)。每请求独立连接 + 线程级硬截止；429 指数退避；
    content 为空（thinking 偶发占预算）→ max_tokens 翻倍重试。"""
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget):
            body = {"model": DSV_MODEL, "max_tokens": _b,
                    "enable_thinking": False, "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(
                DSV_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + DSV_KEY})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["r"] = json.load(resp)
            except Exception as e:      # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=_call, daemon=True, name="dsv4-abl")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += int(u.get("prompt_tokens", 0) or 0)
            c_tok += int(u.get("completion_tokens", 0) or 0)
            txt = d.get("choices", [{}])[0].get("message", {}).get("content", "")
            if txt and txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = "no_text(thinking 占满预算)"
            continue
        e = box.get("e")
        if getattr(e, "code", None) == 429:
            time.sleep(min(30, 5 * (2 ** attempt)))
            last = "429 限流"
            continue
        last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    print(f"[llm_abl] {DSV_MODEL} 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _glm_chat(prompt, max_tokens=None, timeout=240, retries=3,
              temperature=0.0):
    """返回 (text, prompt_tokens, completion_tokens, n_calls, seconds)。
    text 为空 = 全部重试失败（调用方记失败/毒化）。"""
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget):
            body = {"model": GLM_MODEL, "max_tokens": _b,
                    "thinking": {"type": "disabled"},
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(
                GLM_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "x-api-key": GLM_TOKEN,
                         "anthropic-version": "2023-06-01"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["r"] = json.load(resp)
            except Exception as e:      # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=_call, daemon=True, name="glm-abl")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += int(u.get("input_tokens", 0) or 0)
            c_tok += int(u.get("output_tokens", 0) or 0)
            txt = "".join(b.get("text", "")
                          for b in d.get("content", [])
                          if b.get("type") == "text")
            if txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = "no_text(thinking 占满预算)"
            continue
        e = box.get("e")
        code = getattr(e, "code", None)
        if code == 429:
            time.sleep(min(30, 5 * (2 ** attempt)))
            last = "429 限流"
            continue
        last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    print(f"[llm_abl] GLM 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _ds41_chat(prompt, max_tokens=None, timeout=180, retries=2,
               temperature=0.0):
    """DeepSeek 公开 Anthropic 兼容端点（deepseek-4.1-flash-1017，非思考）。
    请求带 thinking:{type:disabled}（实测生效，只返回 text 块）。返回
    (text, prompt_tokens, completion_tokens, n_calls, seconds)。"""
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget):
            body = {"model": DS41_MODEL, "max_tokens": _b,
                    "thinking": {"type": "disabled"}, "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(
                DS41_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "x-api-key": DS41_KEY,
                         "anthropic-version": "2023-06-01"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["r"] = json.load(resp)
            except Exception as e:      # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=_call, daemon=True, name="ds41-abl")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += int(u.get("input_tokens", 0) or 0)
            c_tok += int(u.get("output_tokens", 0) or 0)
            txt = "".join(b.get("text", "")
                          for b in d.get("content", [])
                          if b.get("type") == "text")
            if txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = "no_text(thinking 占满预算)"
            continue
        e = box.get("e")
        code = getattr(e, "code", None)
        if code == 429:
            time.sleep(min(30, 5 * (2 ** attempt)))
            last = "429 限流"
            continue
        last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    print(f"[llm_abl] {DS41_MODEL} 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _dsv4_al_chat(prompt, max_tokens=None, timeout=240, retries=2,
                  temperature=0.0):
    """al_llm 消融：dsv4（deepseek-4-flash-0731 @ claude.md Anthropic 端点）。

    请求带 thinking:{type:disabled}；该端点实测仍可能返回 thinking 块，
    这里**只取 text 块**（只拿生成的代码）。返回 (text, p_tok, c_tok,
    n_calls, seconds)。
    """
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget):
            body = {"model": DSV4_AL_MODEL, "max_tokens": _b,
                    "thinking": {"type": "disabled"},
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(
                DSV4_AL_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "x-api-key": DSV4_AL_KEY,
                         "anthropic-version": "2023-06-01"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["r"] = json.load(resp)
            except Exception as e:      # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=_call, daemon=True, name="dsv4-al")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += (int(u.get("input_tokens", 0) or 0)
                      + int(u.get("cache_creation_input_tokens", 0) or 0)
                      + int(u.get("cache_read_input_tokens", 0) or 0))
            c_tok += int(u.get("output_tokens", 0) or 0)
            txt = "".join(b.get("text", "")
                          for b in d.get("content", [])
                          if b.get("type") == "text")
            if txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = "no_text(thinking 占满预算)"
            continue
        e = box.get("e")
        code = getattr(e, "code", None)
        if code in (429, 500, 502, 503):
            time.sleep(min(30, 5 * (2 ** attempt)))
            last = f"{code} 限流/上游"
            continue
        last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    print(f"[llm_abl] {DSV4_AL_MODEL} 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _alglm_chat(prompt, max_tokens=None, timeout=240, retries=2,
                temperature=0.0):
    """al_llm 消融：glm-5.3-flash @ share-codex.top。

    按更新后的 .config/claude.md：base_url=https://share-codex.top/v1,
    wire_api=responses → POST /v1/responses（必须 stream:true，SSE 增量
    聚合 output_text）；只取生成的文本代码。返回 (text, p_tok, c_tok,
    n_calls, seconds)。
    """
    import urllib.error
    import urllib.request
    max_tokens = max_tokens or _max_tokens_for_backend()
    t0 = time.time()
    p_tok = c_tok = n_calls = 0
    last = ""
    extra = {"effort": "none"}      # 关思考（不被支持时自动退回原生字段）
    for attempt in range(retries + 1):
        budget = max_tokens if attempt == 0 else max_tokens * 2
        box = {}

        def _call(_b=budget, _extra=extra):
            body = {"model": ALGLM_MODEL, "input": prompt,
                    "max_output_tokens": _b, "stream": True,
                    "temperature": temperature}
            if _extra:
                body["reasoning"] = _extra
            req = urllib.request.Request(
                ALGLM_URL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + ALGLM_KEY,
                         "Accept": "text/event-stream",
                         "User-Agent": GPT_UA})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" in ctype:
                        chunks, usage, err = [], {}, None
                        for raw in resp:
                            line = raw.decode("utf-8", "replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                ev = json.loads(payload)
                            except Exception:
                                continue
                            et = ev.get("type") or ""
                            if et == "response.output_text.delta":
                                chunks.append(ev.get("delta") or "")
                            elif et == "response.completed":
                                r = ev.get("response") or {}
                                usage = r.get("usage") or usage
                                if not chunks:
                                    for it in r.get("output") or []:
                                        for c in it.get("content") or []:
                                            if c.get("type") in (
                                                    "output_text", "text"):
                                                chunks.append(c.get("text") or "")
                            elif et in ("response.failed", "error"):
                                err = ev.get("message") or str(ev)[:300]
                        box["r"] = {"text": "".join(chunks),
                                    "usage": usage or {}, "err": err}
                    else:
                        d = json.load(resp)
                        if isinstance(d, dict) and d.get("error"):
                            box["r"] = {"text": "", "usage": {},
                                        "err": str(d.get("error"))[:300]}
                        else:
                            # 非 SSE 的 Responses 对象兜底
                            txt = d.get("output_text") or ""
                            if not txt:
                                for it in d.get("output") or []:
                                    for c in it.get("content") or []:
                                        if c.get("type") in (
                                                "output_text", "text"):
                                            txt += c.get("text") or ""
                            box["r"] = {"text": txt,
                                        "usage": d.get("usage") or {},
                                        "err": None}
            except Exception as e:      # noqa: BLE001
                box["e"] = e
                try:
                    box["ebody"] = e.read().decode("utf-8", "replace")[:500]
                except Exception:
                    box["ebody"] = ""
        t = threading.Thread(target=_call, daemon=True, name="alglm")
        t.start()
        t.join(timeout)
        n_calls += 1
        if t.is_alive():
            last = "hard_timeout"
            continue
        if "r" in box:
            d = box["r"]
            u = d.get("usage") or {}
            p_tok += (int(u.get("input_tokens", 0) or 0)
                      + int(u.get("prompt_tokens", 0) or 0))
            c_tok += (int(u.get("output_tokens", 0) or 0)
                      + int(u.get("completion_tokens", 0) or 0))
            txt = d.get("text") or ""
            if txt.strip():
                return txt, p_tok, c_tok, n_calls, time.time() - t0
            last = f"no_text({d.get('err') or '空响应'})"
            continue
        e = box.get("e")
        code = getattr(e, "code", None)
        ebody = box.get("ebody") or ""
        if code == 400 and extra and any(k in ebody.lower() for k in (
                "unsupported", "reasoning", "unknown", "invalid")):
            extra = {}               # 该网关不接受 reasoning 选项：退回原生字段
            last = "400 字段不支持，退回原生请求"
            continue
        if code in (429, 500, 502, 503, 504):
            time.sleep(min(20, 4 * (2 ** attempt)))
            last = f"{code} 限流/网关错误"
            continue
        last = f"{type(e).__name__}: {e} {ebody[:120]}"
        time.sleep(3 * (attempt + 1))
    print(f"[llm_abl] {ALGLM_MODEL} 全部重试失败（{retries + 1} 次）: {last}",
          flush=True)
    return "", p_tok, c_tok, n_calls, time.time() - t0


def _save_llm_io(api, prompt, raw, model, back, pt, ct, nc, secs, ok):
    """小规模消融中间数据保全：完整提示词、原始回复、逐 API 用量台账。

    只写本腿目录（llm_prompts/、llm_responses/、llm_calls.jsonl），
    不改变生成/执行逻辑；失败也写（ok=False），便于事后归因。
    """
    try:
        pdir = ensure_dir(os.path.join(LEG, "llm_prompts"))
        rdir = ensure_dir(os.path.join(LEG, "llm_responses"))
        safe = str(api).replace("/", "_").replace("\\", "_")
        pp = os.path.join(pdir, safe + ".txt")
        rp = os.path.join(rdir, safe + ".raw.txt")
        with open(pp, "w", encoding="utf-8") as f:
            f.write(prompt or "")
        with open(rp, "w", encoding="utf-8") as f:
            f.write(raw or "")
        rec = {"t": now_str(), "api": api, "backend": back, "model": model,
               "prompt_chars": len(prompt or ""),
               "response_chars": len(raw or ""),
               "prompt_tokens": int(pt or 0),
               "completion_tokens": int(ct or 0), "calls": int(nc or 0),
               "seconds": round(float(secs or 0), 2), "ok": bool(ok),
               "prompt_file": os.path.relpath(pp, LEG),
               "response_file": os.path.relpath(rp, LEG)}
        with _IO_LOCK:
            append_jsonl(os.path.join(LEG, "llm_calls.jsonl"), rec)
    except Exception as e:              # noqa: BLE001
        print(f"[llm_abl] 中间数据落盘失败 {api}: {type(e).__name__}: {e}",
              flush=True)


# ---------------------------------------------------------------------------
# LLM match 模式（2026-11-20 用户裁定）：直接 LLM 臂批量生成与 SF 相同数量的
# "有效程序"（语法正确 + 成功/exception，即能跑完不崩），逐 API 匹配 SF 的
# 变体数（SF_LLM_TARGETS_FILE）。每次调用让 LLM 一次生成 n 个程序（n 由
# max_tokens 决定），每个程序独立包含目标 API，省去"分开合成再合并"的步骤。
# ---------------------------------------------------------------------------
MATCH_SEP = "=====PROGRAM-BOUNDARY====="
# 每后端"单个程序"的平均 completion token 估计（批量生成时程序更紧凑），
# 用于按 max_tokens 推 n（一次生成尽可能多的程序）。
_EST_TOKENS_PER_PROG = {"gpt": 220, "glm": 450, "ds41": 350,
                        "deepseek": 450, "dsv4": 350, "alglm": 450}


def _match_env(key, default):
    return os.environ.get(key, default)


def _default_batch_n():
    """n = 按 max_tokens 预算能塞下的程序数（留 200 token 分隔/围栏余量）。"""
    cap = int(_match_env("SF_LLM_BATCH_N", "0") or 0)
    if cap > 0:
        return cap
    est = _EST_TOKENS_PER_PROG.get(BACKEND, 450)
    n = max(1, (_max_tokens_for_backend() - 200) // est)
    return min(n, 24)


def _load_match_targets():
    """读取 SF 每 API 有效程序数目标 {api: K}。"""
    path = _match_env("SF_LLM_TARGETS_FILE", "")
    if path and os.path.exists(path):
        return load_json(path) or {}
    p = os.path.join(LEG, "sf_variant_targets.json")
    return load_json(p) or {}


def _syntax_ok(code):
    try:
        compile(code, "<llm>", "exec")
        return True
    except Exception:
        return False


def _length_bounds(length):
    """长度约束区间：SF 中位行数 L 的 ±20%（向下/向上取整）。"""
    L = int(length)
    low = max(1, (L * 4) // 5)
    high = max(low, (L * 6 + 4) // 5)
    return low, high


def _code_lines(code):
    s = (code or "").strip()
    return len(s.splitlines()) if s else 0


def _length_ok(code, length):
    if not length:
        return True
    low, high = _length_bounds(length)
    return low <= _code_lines(code) <= high


def _spec_of(t):
    """targets 值兼容旧格式 int 与新格式 {n, lines, chars}。"""
    if isinstance(t, dict):
        return (int(t.get("n") or 1), t.get("lines"), t.get("chars"))
    return (int(t or 1), None, None)


def _batch_prompt(api, doc, model, n, length=None):
    length_block = ""
    if length:
        low, high = _length_bounds(length)
        length_block = (
            f"## 长度约束（强制，违反即丢弃）\n"
            f"每个程序的总行数（含 import 与空行，按 splitlines 计）必须落在 "
            f"{low}–{high} 行之间，目标 {int(length)} 行。\n"
            f"如果核心用例不足 {low} 行，请补充更多不同的输入用例、边界断言、"
            f"dtype/形状组合或异常路径，使程序达到该行数；"
            f"禁止用注释、空行或重复代码凑行数；代码要紧凑，使用简短变量名，"
            f"去掉所有非必要字符以节省输出。\n"
            f"输出每个程序前先核对它的行数。\n\n")
    return (
        f"用 Python 为以下深度学习框架 API 生成 {n} 个互不相同、完整、可独立"
        f"执行的测试程序。\n\n"
        f"## API：{api}\n\n"
        f"## API 文档\n{doc}\n\n"
        f"## API 语义模型（结构化）\n{model}\n\n"
        f"{length_block}"
        f"## 要求\n"
        f"1. 每个程序都直接调用目标 API {api}，覆盖其主要执行路径；\n"
        f"2. {n} 个程序要互不相同，分别覆盖不同边界/极端取值（0、-1、空形状、"
        f"极大/极小值、特殊浮点）与真实使用场景；\n"
        f"3. 相邻两个程序之间用单独一行 {MATCH_SEP} 分隔；\n"
        f"4. 只输出可执行 Python 代码与分隔符，禁止解释、说明性注释、"
        f"markdown 围栏；\n"
        f"5. 每个程序语法正确、可独立运行。")


def _template_prompt(api, tmpl, part, n, length=None):
    """al_llm 消融（2026-12-23）：纯 LLM 提示词 = 与 SF 相同的语义模板信息
    （init_code / 参数类型 / 功能交互 / 语法约束）+ 一句生成调用该 API 代码
    的提示词。唯一限制：最终程序行数与 SF 看齐（中位行数 ±20%）。"""
    init_code = (tmpl.get("init_code") or "").strip()
    constraint = (tmpl.get("constraints") or "").strip()
    if isinstance(part, dict):
        dtype_info = {k: v for k, v in part.items()
                      if k != "api_interaction"}
        interaction = part.get("api_interaction", "") or ""
    else:
        dtype_info, interaction = {}, ""
    length_block = ""
    if length:
        low, high = _length_bounds(length)
        length_block = (
            f"每个程序的总行数须在 {low}–{high} 行之间（目标 {int(length)} 行）；")
    return (
        f"以下是一个 API 的语义模板信息：\n"
        f"API：{api}\n"
        f"初始代码：\n{init_code}\n"
        f"参数类型：{json.dumps(dtype_info, ensure_ascii=False)}\n"
        f"功能交互：{interaction}\n"
        f"语法约束：{constraint}\n\n"
        f"请生成 {n} 个调用该 API 的 Python 测试程序；{length_block}"
        f"相邻程序之间用单独一行 {MATCH_SEP} 分隔；"
        f"只输出可执行 Python 代码，不要解释、注释或 markdown 标记。")


def _split_batch(text):
    """把批量回复切成多个代码片段。优先按分隔行；失败回退到 ``` 围栏。"""
    from llm_util import strip_code_fences
    lines = (text or "").splitlines()
    parts, cur = [], []
    for ln in lines:
        if MATCH_SEP in ln:
            if cur:
                parts.append("\n".join(cur).strip())
                cur = []
            continue
        cur.append(ln)
    if cur:
        parts.append("\n".join(cur).strip())
    parts = [p for p in parts if p.strip()]
    if len(parts) <= 1:
        # 围栏回退：```python ... ``` 或 ``` ... ```
        fenced = []
        buf, in_fence = [], False
        for ln in lines:
            s = ln.strip()
            if s.startswith("```"):
                if in_fence:
                    if buf:
                        fenced.append("\n".join(buf).strip())
                    buf = []
                in_fence = not in_fence
                continue
            if in_fence:
                buf.append(ln)
        if fenced:
            parts = [strip_code_fences(p) for p in fenced]
    return parts


def _count_valid(api, mut_root):
    """一个 API 目录的有效程序数 = fused_results 里 success+exception 的
    去重 case 数（语法错已在生成阶段筛掉，崩溃/超时不计）。"""
    d = os.path.join(mut_root, api.replace(".", "_") + "__c0")
    rp = os.path.join(d, "fused_results.jsonl")
    if not os.path.exists(rp):
        return 0
    last = {}
    for line in open(rp, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        ci = r.get("case")
        if isinstance(ci, int):
            last[ci] = r.get("status")
    return sum(1 for s in last.values() if s in ("success", "exception"))


def _gen_api_batch(api, target_n, helps, extracts, _gen, _model, temp,
                   batch_n, seeds_dir, length=None, tmpls=None):
    """为单个 API 批量生成程序，直到 seeds/<api>/ 里"语法正确且长度落在
    SF 中位行数 ±20% 内"的程序数 >= target_n（幂等：已存在的 .py 文件计为
    已生成，续跑安全）。返回 (api, written)。"""
    import hashlib
    import companion
    api_dir = ensure_dir(os.path.join(seeds_dir, api))
    written = sum(1 for fn in os.listdir(api_dir) if fn.endswith(".py"))
    idx = written
    doc = (helps.get(api) or "")[:1600]
    model = json.dumps((extracts.get(api) or {}).get("semantics") or {},
                       ensure_ascii=False)[:2200]
    tmpl = (tmpls or {}).get(api) if tmpls is not None else None
    parts = (tmpl or {}).get("param_partitions") or []
    seen = set()
    for fn in os.listdir(api_dir):
        if fn.endswith(".py"):
            try:
                seen.add(hashlib.md5(
                    open(os.path.join(api_dir, fn), "rb").read()).hexdigest())
            except Exception:
                pass
    rounds = 0
    # 长度约束下批量不能太大：模型会为塞进 n 个程序而压缩每段长度
    # （实测 n=8 时普遍 6–7 行，n=4 时能按要求写满）
    eff_batch = 4 if length else batch_n
    extra_rounds = 10 if length else 4
    max_rounds = max(extra_rounds, (target_n - written) // max(1, eff_batch)
                     + extra_rounds)
    fails = 0
    _max_fails = int(_match_env("SF_LLM_MAX_FAILS", "6") or 6)
    while written < target_n and rounds < max_rounds:
        rounds += 1
        n = min(eff_batch, target_n - written)
        if length:
            est = max(80, int(length) * 14)
            by_budget = max(1, (_max_tokens_for_backend() - 200) // est)
            n = min(n, by_budget)
        if tmpls is not None:
            part = parts[(rounds - 1) % len(parts)] if parts else {}
            prompt = _template_prompt(api, tmpl or {}, part, n, length=length)
        else:
            prompt = _batch_prompt(api, doc, model, n, length=length)
        t0 = time.time()
        raw, pt, ct, nc = "", 0, 0, 0
        try:
            raw, pt, ct, nc, _s = _gen(prompt, temperature=temp)
        except Exception as e:                       # noqa: BLE001
            print(f"[llm_match] {api} 生成调用异常: {type(e).__name__}: {e}",
                  flush=True)
        got = 0
        for frag in _split_batch(raw):
            frag = frag.strip()
            if not frag or not _syntax_ok(frag):
                continue
            if not _length_ok(frag, length):
                continue
            h = hashlib.md5(frag.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            fn = f"{api.replace('.', '_')}_{idx}.py"
            with open(os.path.join(api_dir, fn), "w", encoding="utf-8") as f:
                f.write(frag + "\n")
            idx += 1
            written += 1
            got += 1
            if written >= target_n:
                break
        try:
            companion.record_tokens(
                _model, step="llm_match_gen", api=api,
                prompt_tokens=pt, completion_tokens=ct,
                seconds=time.time() - t0, failed=(got == 0))
        except Exception:
            pass
        # 中间数据：原始回复 + 逐调用台账
        try:
            with _IO_LOCK:
                rdir = ensure_dir(os.path.join(LEG, "llm_responses"))
                safe = api.replace("/", "_").replace("\\", "_")
                rp = os.path.join(rdir, f"{safe}.raw.{rounds}.txt")
                with open(rp, "w", encoding="utf-8") as f:
                    f.write(raw or "")
                pdir = ensure_dir(os.path.join(LEG, "llm_prompts"))
                pp = os.path.join(pdir, f"{safe}.r{rounds}.txt")
                with open(pp, "w", encoding="utf-8") as f:
                    f.write(prompt or "")
                append_jsonl(os.path.join(LEG, "llm_calls.jsonl"), {
                    "t": now_str(), "api": api, "backend": BACKEND,
                    "model": _model, "mode": "match_batch",
                    "round": rounds, "n_asked": n, "n_produced": got,
                    "prompt_chars": len(prompt or ""),
                    "response_chars": len(raw or ""),
                    "prompt_tokens": int(pt or 0),
                    "completion_tokens": int(ct or 0),
                    "calls": int(nc or 0),
                    "seconds": round(time.time() - t0, 2),
                    "ok": got > 0,
                    "prompt_file": os.path.relpath(pp, LEG),
                    "response_file": os.path.relpath(rp, LEG)})
        except Exception:
            pass
        if got == 0:
            fails += 1
            if fails >= _max_fails:
                print(f"[llm_match] {api} 连续 {fails} 次无产出（后端异常？），"
                      f"提前结束", flush=True)
                break
            time.sleep(1)                # 分隔/生成失败，轻微退避
        else:
            fails = 0
    return api, written


def _mut_prompt(api, seed, n, length):
    low, high = _length_bounds(length) if length else (1, 10 ** 6)
    len_txt = (f"4. 每个变异体的总行数必须落在 {low}–{high} 行"
               f"（目标 {int(length)} 行）；代码要紧凑：不要注释、不要多余空行、"
               f"使用简短变量名，每行只做一件事；输出前逐个核对行数；\n"
               ) if length else ""
    return (
        f"下面是一个针对 API {api} 的 Python 测试程序（种子）：\n\n"
        f"```python\n{seed}\n```\n\n"
        f"请基于该种子程序生成 {n} 个变异体。要求：\n"
        f"1. 保留种子的整体结构（import、API 调用方式），只对输入值、边界、"
        f"形状、dtype、参数组合做变异；\n"
        f"2. 覆盖边界与极端取值（0、-1、空形状、极大/极小值、特殊浮点）；\n"
        f"3. 每个变异体是完整、可独立运行的程序；\n"
        f"{len_txt}"
        f"{'5' if length else '4'}. 相邻变异体之间用单独一行 {MATCH_SEP} 分隔；\n"
        f"{'6' if length else '5'}. 只输出 Python 代码与分隔符，禁止解释、"
        f"注释或 markdown 围栏。")


def _gen_seed(api, helps, extracts, _gen, _model, temp, seeds_dir, length):
    """每个 API 先生成 1 个种子程序（长度受 SF 中位行数 ±20% 约束）。"""
    import hashlib
    import companion
    api_dir = ensure_dir(os.path.join(seeds_dir, api))
    path = os.path.join(api_dir, f"{api.replace('.', '_')}_0.py")
    if os.path.exists(path):
        try:
            return open(path, encoding="utf-8").read()
        except Exception:
            return ""
    doc = (helps.get(api) or "")[:1600]
    model = json.dumps((extracts.get(api) or {}).get("semantics") or {},
                       ensure_ascii=False)[:2200]
    for attempt in range(6):
        prompt = _batch_prompt(api, doc, model, 1, length=length)
        t0 = time.time()
        raw, pt, ct, nc = "", 0, 0, 0
        try:
            raw, pt, ct, nc, _s = _gen(prompt, temperature=temp)
        except Exception as e:                       # noqa: BLE001
            print(f"[llm_match] {api} 种子生成异常: {type(e).__name__}: {e}",
                  flush=True)
        ok = False
        for frag in _split_batch(raw):
            frag = frag.strip()
            if not frag or not _syntax_ok(frag) or not _length_ok(frag, length):
                continue
            with open(path, "w", encoding="utf-8") as f:
                f.write(frag + "\n")
            ok = True
            break
        try:
            companion.record_tokens(
                _model, step="llm_seed_gen", api=api,
                prompt_tokens=pt, completion_tokens=ct,
                seconds=time.time() - t0, failed=not ok)
        except Exception:
            pass
        try:
            with _IO_LOCK:
                rdir = ensure_dir(os.path.join(LEG, "llm_responses"))
                safe = api.replace("/", "_").replace("\\", "_")
                rp = os.path.join(rdir, f"{safe}.seed.{attempt}.txt")
                with open(rp, "w", encoding="utf-8") as f:
                    f.write(raw or "")
                append_jsonl(os.path.join(LEG, "llm_calls.jsonl"), {
                    "t": now_str(), "api": api, "backend": BACKEND,
                    "model": _model, "mode": "seed", "round": attempt + 1,
                    "n_asked": 1, "n_produced": 1 if ok else 0,
                    "prompt_chars": len(prompt or ""),
                    "response_chars": len(raw or ""),
                    "prompt_tokens": int(pt or 0),
                    "completion_tokens": int(ct or 0),
                    "calls": int(nc or 0),
                    "seconds": round(time.time() - t0, 2), "ok": ok,
                    "response_file": os.path.relpath(rp, LEG)})
        except Exception:
            pass
        if ok:
            break
        time.sleep(1)
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


def _gen_mutations(api, target_total, seed, _gen, _model, temp, seeds_dir,
                   length, batch_n=4):
    """基于种子批量生成边界变异体，直到 seeds/<api>/ 程序数 >= target_total。"""
    import hashlib
    import companion
    api_dir = ensure_dir(os.path.join(seeds_dir, api))
    files = sorted(f for f in os.listdir(api_dir) if f.endswith(".py"))
    written = len(files)
    idx = written
    seen = set()
    for fn in files:
        try:
            seen.add(hashlib.md5(
                open(os.path.join(api_dir, fn), "rb").read()).hexdigest())
        except Exception:
            pass
    rounds = 0
    max_rounds = max(6, (target_total - written) // max(1, batch_n) + 6)
    while written < target_total and rounds < max_rounds:
        rounds += 1
        n = min(batch_n, target_total - written)
        prompt = _mut_prompt(api, seed, n, length)
        t0 = time.time()
        raw, pt, ct, nc = "", 0, 0, 0
        try:
            raw, pt, ct, nc, _s = _gen(prompt, temperature=temp)
        except Exception as e:                       # noqa: BLE001
            print(f"[llm_match] {api} 变异调用异常: {type(e).__name__}: {e}",
                  flush=True)
        got = 0
        for frag in _split_batch(raw):
            frag = frag.strip()
            if not frag or not _syntax_ok(frag) or not _length_ok(frag, length):
                continue
            h = hashlib.md5(frag.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            fn = f"{api.replace('.', '_')}_{idx}.py"
            with open(os.path.join(api_dir, fn), "w", encoding="utf-8") as f:
                f.write(frag + "\n")
            idx += 1
            written += 1
            got += 1
            if written >= target_total:
                break
        try:
            companion.record_tokens(
                _model, step="llm_mutate", api=api,
                prompt_tokens=pt, completion_tokens=ct,
                seconds=time.time() - t0, failed=(got == 0))
        except Exception:
            pass
        try:
            with _IO_LOCK:
                rdir = ensure_dir(os.path.join(LEG, "llm_responses"))
                safe = api.replace("/", "_").replace("\\", "_")
                rp = os.path.join(rdir, f"{safe}.mut.{rounds}.txt")
                with open(rp, "w", encoding="utf-8") as f:
                    f.write(raw or "")
                append_jsonl(os.path.join(LEG, "llm_calls.jsonl"), {
                    "t": now_str(), "api": api, "backend": BACKEND,
                    "model": _model, "mode": "mutate", "round": rounds,
                    "n_asked": n, "n_produced": got,
                    "prompt_chars": len(prompt or ""),
                    "response_chars": len(raw or ""),
                    "prompt_tokens": int(pt or 0),
                    "completion_tokens": int(ct or 0),
                    "calls": int(nc or 0),
                    "seconds": round(time.time() - t0, 2), "ok": got > 0,
                    "response_file": os.path.relpath(rp, LEG)})
        except Exception:
            pass
        if got == 0:
            time.sleep(1)
    return written


def stage_llm_match():
    """match 模式：每 API 批量生成到 SF 同数目有效程序（success+exception），
    语法错/崩溃/超时筛除并补生成；覆盖率与 SF 同后端同口径。"""
    import shutil
    import fused_fuzz
    import companion
    from concurrent.futures import ThreadPoolExecutor, as_completed

    targets = _load_match_targets()
    spec = {a: _spec_of(t) for a, t in targets.items()}
    temp = float(_match_env("SF_LLM_TEMPERATURE", "0.7"))
    batch_n = _default_batch_n()
    _has_len = any(s[1] for s in spec.values())
    seed_mutate = _match_env("SF_LLM_SEED_MUTATE", "0") == "1"
    max_topup = int(_match_env("SF_LLM_MAX_TOPPUP", "6" if _has_len else "3"))
    overshoot = float(_match_env("SF_LLM_OVERSHOOT", "1.0"))

    seeds_dir = ensure_dir(os.path.join(LEG, "seeds"))
    helps = {a: (r.get("help_msg") or "")
             for a, r in _api_records(os.path.join(LEG, "help.jsonl")).items()}
    extracts = _api_records(os.path.join(LEG, "extract.jsonl"))
    _tpl_mode = _match_env("SF_LLM_TEMPLATE_PROMPT", "0") == "1"
    tmpls = (_api_records(os.path.join(LEG, "partition.jsonl"))
             if _tpl_mode else None)
    _gen = {"deepseek": _dsv4_chat, "glm": _glm_chat, "gpt": _gpt_chat,
            "ds41": _ds41_chat, "dsv4": _dsv4_al_chat,
            "alglm": _alglm_chat}[BACKEND]
    _model = {"deepseek": DSV_MODEL, "glm": GLM_MODEL, "gpt": GPT_MODEL,
              "ds41": DS41_MODEL, "dsv4": DSV4_AL_MODEL,
              "alglm": ALGLM_MODEL}[BACKEND]
    todo = [a for a in PLANNED if a not in POISON_APIS]
    save_json(os.path.join(LEG, "llm_abl_model.json"), {
        "backend": BACKEND, "model": _model,
        "endpoint": {"deepseek": DSV_URL, "glm": GLM_URL,
                     "gpt": GPT_URL, "ds41": DS41_URL,
                     "dsv4": DSV4_AL_URL, "alglm": ALGLM_URL}[BACKEND],
        "mode": ("match-variants (批量生成 n 程序/调用，非思考，"
                 "temperature>0 提多样性，追平 SF 有效程序数)"),
        "prompt_mode": ("sf_semantic_template" if _tpl_mode else "doc+semantic"),
        "match": {"targets_file": _match_env("SF_LLM_TARGETS_FILE", ""),
                  "targets_n": len(targets), "temperature": temp,
                  "batch_n": batch_n, "max_topup": max_topup,
                  "overshoot": overshoot},
        "max_tokens": _max_tokens_for_backend(),
        "note": "LLM 直生成批量匹配 SF 变体数（有效=语法正确+success/exception）"})
    print(f"[llm_match] 待匹配 {len(todo)} 个 API，目标总变体数 "
          f"{sum(spec.get(a, (1, None, None))[0] for a in todo)}，"
          f"长度约束 {'ON' if _has_len else 'OFF'}，温度 {temp}，批量 {batch_n}",
          flush=True)

    # ---- 阶段 A：并发批量生成到 target*overshoot ----
    gen_target = {a: max(1, int(spec.get(a, (1, None, None))[0] * overshoot))
                  for a in todo}
    workers = max(1, int(config.get("sf_llm_workers",
                    json.loads(os.environ.get("R2_OVERRIDES_JSON") or "{}"))
                 or 4))
    n_written = 0
    if seed_mutate:
        # 阶段 A1：每 API 先固定生成 1 个种子（长度受 ±20% 约束）
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_gen_seed, a, helps, extracts, _gen, _model,
                              temp, seeds_dir,
                              spec.get(a, (1, None, None))[1]): a
                    for a in todo}
            seed_ok = set()
            for fut in as_completed(futs):
                api = futs[fut]
                try:
                    seed = fut.result()
                except Exception:
                    seed = ""
                if seed:
                    seed_ok.add(api)
                    n_written += 1
                STATE.mark_api(api, "llm_seed", "done" if seed else "failed")
            todo = [a for a in todo if a in seed_ok]
        STATE.flush()
        print(f"[llm_match] 种子完成 {len(todo)}/{len(PLANNED)}，开始边界变异",
              flush=True)
        # 阶段 A2：基于种子批量变异到目标数量
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for a in todo:
                seed = open(os.path.join(seeds_dir, a,
                                         f"{a.replace('.', '_')}_0.py"),
                            encoding="utf-8", errors="replace").read()
                futs[ex.submit(_gen_mutations, a, gen_target[a], seed,
                               _gen, _model, temp, seeds_dir,
                               spec.get(a, (1, None, None))[1])] = a
            for fut in as_completed(futs):
                api = futs[fut]
                try:
                    written = fut.result()
                except Exception as e:              # noqa: BLE001
                    print(f"[llm_match] {api} 变异失败: {e}", flush=True)
                    written = 0
                n_written += max(0, written - 1)
                STATE.mark_api(api, "llm_match", "gen", written=written)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_gen_api_batch, a, gen_target[a], helps, extracts,
                              _gen, _model, temp, batch_n, seeds_dir,
                              spec.get(a, (1, None, None))[1], tmpls): a
                    for a in todo}
            for fut in as_completed(futs):
                api, written = fut.result()
                n_written += written
                STATE.mark_api(api, "llm_match", "gen", written=written)
    STATE.flush()
    print(f"[llm_match] 生成阶段完成，共写 {n_written} 个程序", flush=True)

    # ---- 阶段 B：执行 + 计数 + 补生成 ----
    fuzz_res = _setup_fuzz_dirs()
    if os.environ.get("SF_COV_DIR"):
        _install_measured_one_run()
    stall = int(config.get("sf_stall_timeout_s",
                           json.loads(os.environ.get("R2_OVERRIDES_JSON")
                                    or "{}")))
    fused_fuzz.start_progress_watchdog(threshold=stall, interval=60)
    mut_root = ensure_dir(os.path.join(LEG, f"mutated_codes_{LIB}"))
    dir_map = {}
    n_skip = 0

    def _exec_round():
        """把 seeds 里尚未执行的新程序拷进 mutated 目录并融合执行。"""
        n_new = 0
        for api in todo:
            src = os.path.join(seeds_dir, api)
            if not os.path.isdir(src):
                continue
            key = api.replace(".", "_") + "__c0"
            dst = os.path.join(mut_root, key)
            if os.path.basename(dst) in fused_fuzz._exec_poison():
                ensure_dir(dst)
                fused_fuzz._poison_skip_dir(dst)
                dir_map[key] = api
                continue
            ensure_dir(dst)
            dir_map[key] = api
            for fn in sorted(os.listdir(src)):
                if fn.endswith(".py"):
                    tgt = os.path.join(dst, fn)
                    if not os.path.exists(tgt):
                        shutil.copy(os.path.join(src, fn), tgt)
                        n_new += 1
            if not _fused_done(dst):
                fused_fuzz.submit_fused(dst, fuzz_res)
        if n_new:
            fused_fuzz.wait_all()
            try:
                _sync_fuzz_categories(fuzz_res, mut_root)
            except Exception as _e:
                print(f"[llm_match] 分类重建失败: {_e}", flush=True)
        return n_new

    for topup in range(max_topup + 1):
        _exec_round()
        shortfall = {}
        for api in todo:
            valid = _count_valid(api, mut_root)
            need = (spec.get(api, (1, None, None))[0] or 1)
            if valid < need:
                shortfall[api] = need - valid
        if not shortfall:
            print(f"[llm_match] 第 {topup} 轮后全部达标", flush=True)
            break
        print(f"[llm_match] 第 {topup} 轮后 {len(shortfall)} 个 API 未达标，"
              f"补生成 {sum(shortfall.values())} 个", flush=True)
        for api, need in shortfall.items():
            ln = spec.get(api, (1, None, None))[1]
            tgt = spec.get(api, (1, None, None))[0] or 1
            cap = int(tgt * 1.15) + 2
            cur = sum(1 for fn in os.listdir(os.path.join(seeds_dir, api))
                      if fn.endswith(".py")) if os.path.isdir(
                          os.path.join(seeds_dir, api)) else 0
            extra = min(cap - cur, max(1, int(need * 1.2) + 1))
            if extra <= 0:
                continue
            if seed_mutate:
                sp = os.path.join(seeds_dir, api,
                                  f"{api.replace('.', '_')}_0.py")
                seed = open(sp, encoding="utf-8", errors="replace").read() \
                    if os.path.exists(sp) else ""
                if seed:
                    _gen_mutations(api, cur + extra, seed, _gen, _model,
                                   temp, seeds_dir, ln)
                    continue
            _gen_api_batch(api, cur + extra, helps, extracts, _gen, _model,
                           temp, batch_n, seeds_dir, ln, tmpls)

    fused_fuzz.stop_progress_watchdog()
    for api in todo:
        d = os.path.join(mut_root, api.replace(".", "_") + "__c0")
        if os.path.isdir(d) and _fused_done(d):
            STATE.mark_api(api, "execute", "done")
        else:
            STATE.mark_api(api, "execute", "failed")
    STATE.flush()
    save_json(os.path.join(LEG, "dir_map.json"), dir_map)
    n_var = sum(
        sum(1 for fn in os.listdir(os.path.join(mut_root, d))
            if fn.endswith(".py") and fn != "__fused__.py")
        for d in os.listdir(mut_root) if os.path.isdir(os.path.join(mut_root, d)))
    STATE.set_counter("variants", n_var)
    results = {}
    for cat in ("success", "runerror", "runcrash", "timeout", "exception"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        results[cat] = sum(1 for _ in open(p, encoding="utf-8")) \
            if os.path.exists(p) else 0
    print(f"[llm_match] 完成 variants={n_var} results={results}", flush=True)
    return {"variants": n_var, "exec_poison_skip": n_skip, "results": results}


def stage_llm_generate():
    """LLM_abl：只做"生成"——拿到 API 模型（extract.jsonl）+ 文档
    （help.jsonl），直接让生成 LLM 各 API 产生一段完整测试程序；无分解重组、
    无边界变异。生成 LLM 由 LLM_ABL_BACKEND 选择（deepseek 默认非思考 /
    glm）；毒 API（超时/OOM/超大内存/缺输入）直接跳过。
    落 seeds/<api>/<api 点转下划线>_0.py。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import companion
    from llm_util import strip_code_fences

    seeds_dir = os.path.join(LEG, "seeds")
    os.makedirs(seeds_dir, exist_ok=True)
    helps = {a: (r.get("help_msg") or "")
             for a, r in _api_records(os.path.join(LEG, "help.jsonl")).items()}
    extracts = _api_records(os.path.join(LEG, "extract.jsonl"))
    done = {a for a in PLANNED if STATE.api_done(a, "llm_generate")}
    todo = [a for a in PLANNED if a not in done and a not in POISON_APIS]
    skipped = [a for a in PLANNED if a not in done and a in POISON_APIS]
    _gen = {"deepseek": _dsv4_chat, "glm": _glm_chat, "gpt": _gpt_chat,
            "ds41": _ds41_chat, "dsv4": _dsv4_al_chat,
            "alglm": _alglm_chat}[BACKEND]
    _model = {"deepseek": DSV_MODEL, "glm": GLM_MODEL, "gpt": GPT_MODEL,
              "ds41": DS41_MODEL, "dsv4": DSV4_AL_MODEL,
              "alglm": ALGLM_MODEL}[BACKEND]
    print(f"[llm_abl] 待生成 {len(todo)} / 毒跳过 {len(skipped)} / 已有 "
          f"{len(done)}（{_model} 直接生成，非思考）", flush=True)
    save_json(os.path.join(LEG, "llm_abl_model.json"), {
        "backend": BACKEND, "model": _model,
        "endpoint": {"deepseek": DSV_URL, "glm": GLM_URL,
                     "gpt": GPT_URL, "ds41": DS41_URL,
                     "dsv4": DSV4_AL_URL, "alglm": ALGLM_URL}[BACKEND],
        "mode": ("non-thinking (deepseek 默认 reasoning=0 / glm 请求 thinking:"
                 "disabled / gpt-6-sol reasoning_effort=none / "
                 "deepseek-4.1-flash thinking:disabled)"),
        "max_tokens": _max_tokens_for_backend(), "temperature": 0.0,
        "keep_llm_io": _KEEP_LLM_IO,
        "note": "LLM_abl 消融臂：LLM 直生成替代分解重组+边界变异，只替换 LLM"})
    for a in skipped:
        STATE.mark_api(a, "llm_generate", "skipped", reason="poison")

    _helpcap = 1600
    _modelcap = 2200

    def _prompt(api, doc, model):
        return (
            f"用 Python 为以下深度学习框架 API 生成一段完整、可执行的测试程序。\n\n"
            f"## API：{api}\n\n"
            f"## API 文档\n{doc}\n\n"
            f"## API 语义模型（结构化）\n{model}\n\n"
            f"## 要求\n"
            f"1. 按目标 API 的标准用法构造真实输入，调用目标 API 并覆盖其主要执行路径；\n"
            f"2. 在核心调用的基础上覆盖边界/极端取值（如 0、-1、空形状、极大/极小值、"
            f"特殊浮点）与真实使用场景；\n"
            f"3. 只输出可执行的 Python 代码片段，禁止任何解释、注释、markdown 标记；\n"
            f"4. 代码必须简洁，只包含核心测试逻辑；\n"
            f"5. 确保语法正确，可直接运行并完成上述覆盖。")

    def _one(api):
        doc = (helps.get(api) or "")[:_helpcap]
        model = json.dumps((extracts.get(api) or {}).get("semantics") or {},
                         ensure_ascii=False)[:_modelcap]
        prompt = _prompt(api, doc, model)
        t0 = time.time()
        raw = ""
        code = ""
        pt = ct = nc = 0
        try:
            raw, pt, ct, nc, _secs = _gen(prompt)
        except Exception as e:
            print(f"[llm_abl] {api} 调用失败: {type(e).__name__}: {e}", flush=True)
        code = strip_code_fences(raw or "")
        ok = bool(code.strip())
        if _KEEP_LLM_IO:
            _save_llm_io(api, prompt, raw, _model, BACKEND, pt, ct, nc,
                         time.time() - t0, ok)
        try:
            companion.record_tokens(
                _model, step="llm_abl_gen", api=api,
                prompt_tokens=pt, completion_tokens=ct,
                seconds=time.time() - t0, failed=not ok)
        except Exception:
            pass
        if not code.strip():
            STATE.mark_api(api, "llm_generate", "failed")
            return api, False
        api_dir = os.path.join(seeds_dir, api)
        os.makedirs(api_dir, exist_ok=True)
        with open(os.path.join(api_dir, f"{api.replace('.', '_')}_0.py"),
                 "w", encoding="utf-8") as f:
            f.write(code)
        STATE.mark_api(api, "llm_generate", "done",
                     seconds=round(time.time() - t0, 1))
        MON.api(api, "llm_generate", "done", time.time() - t0)
        return api, True

    workers = max(1, int(config.get("sf_llm_workers",
                    json.loads(os.environ.get("R2_OVERRIDES_JSON") or "{}"))
                 or 8))
    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, a): a for a in todo}
        for fut in as_completed(futs):
            api, ok = fut.result()
            n_ok += ok
            n_fail += (not ok)
            if (n_ok + n_fail) % 100 == 0:
                print(f"[llm_abl] 生成 {n_ok} 成功 / {n_fail} 失败 ...",
                      flush=True)
    for a in PLANNED:
        if a not in extracts and a not in done:
            STATE.mark_api(a, "llm_generate", "skipped", reason="no_extract")
    STATE.flush()
    return {"generated": n_ok, "failed": n_fail, "skipped": len(skipped)}


def stage_llm_execute():
    """LLM_abl：把每个 API 的 1 个直接生成程序作为唯一变体放进
    mutated_codes_<lib>/<api 点转下划线>__c0/0_seed.py 执行；无边界变异、
    无功能变异。覆盖率与 SF 同后端（fused 融合执行 + r2 覆盖率包装，
    框架 import 计入）；执行级毒化目录（SF_EXEC_POISON_FILE）同样跳过。"""
    import fused_fuzz
    import shutil
    fuzz_res = _setup_fuzz_dirs()
    if os.environ.get("SF_COV_DIR"):
        _install_measured_one_run()
    stall = int(config.get("sf_stall_timeout_s",
                           json.loads(os.environ.get("R2_OVERRIDES_JSON")
                                    or "{}")))
    fused_fuzz.start_progress_watchdog(threshold=stall, interval=60)
    mut_root = os.path.join(LEG, f"mutated_codes_{LIB}")
    ensure_dir(mut_root)
    dir_map = {}
    n = 0
    n_skip = 0
    for api in PLANNED:
        src = os.path.join(LEG, "seeds", api)
        key = api.replace(".", "_") + "__c0"
        dst = os.path.join(mut_root, key)
        if os.path.basename(dst) in fused_fuzz._exec_poison():
            ensure_dir(dst)
            fused_fuzz._poison_skip_dir(dst)     # 幂等：写齐 poison_skip 判完成
            dir_map[key] = api
            n_skip += 1
            continue
        if not os.path.isdir(src):
            STATE.mark_api(api, "execute", "failed", reason="no_seed")
            continue
        ensure_dir(dst)
        dir_map[key] = api
        for fn in sorted(os.listdir(src)):
            if fn.endswith(".py"):
                target = os.path.join(dst, fn)
                if not os.path.exists(target):
                    shutil.copy(os.path.join(src, fn), target)
                n += 1
        if not _fused_done(dst):
            fused_fuzz.submit_fused(dst, fuzz_res)
    fused_fuzz.wait_all()
    try:
        _sync_fuzz_categories(fuzz_res, mut_root)
    except Exception as _e:
        print(f"[llm_abl] 分类文件重建失败: {_e}", flush=True)
    for api in PLANNED:
        d = os.path.join(mut_root, api.replace(".", "_") + "__c0")
        if os.path.isdir(d) and _fused_done(d):
            STATE.mark_api(api, "execute", "done")
        else:
            STATE.mark_api(api, "execute", "failed")
    fused_fuzz.stop_progress_watchdog()
    STATE.flush()
    save_json(os.path.join(LEG, "dir_map.json"), dir_map)
    STATE.set_counter("variants", n)
    results = {}
    for cat in ("success", "runerror", "runcrash", "timeout", "exception"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        results[cat] = sum(1 for _ in open(p, encoding="utf-8")) \
            if os.path.exists(p) else 0
    return {"variants": n, "exec_poison_skip": n_skip, "results": results}


def stage_execute_seeds():
    """no_boundary：种子直接作为变体执行（不做 AST 变异）。"""
    import fused_fuzz
    import shutil
    fuzz_res = _setup_fuzz_dirs()
    if os.environ.get("SF_COV_DIR"):
        _install_measured_one_run()
    mut_root = os.path.join(LEG, f"mutated_codes_{LIB}")
    ensure_dir(mut_root)
    n = 0
    for api in PLANNED:
        src = os.path.join(LEG, "seeds", api)
        if not os.path.isdir(src):
            STATE.mark_api(api, "mutate", "failed", reason="no_seed")
            continue
        dst = os.path.join(mut_root, api.replace(".", "_"))
        ensure_dir(dst)
        for fn in sorted(os.listdir(src)):
            if fn.endswith(".py"):
                target = os.path.join(dst, fn)
                if not os.path.exists(target):
                    shutil.copy(os.path.join(src, fn), target)
                n += 1
        if not _fused_done(dst):
            fused_fuzz.submit_fused(dst, fuzz_res)
    fused_fuzz.wait_all()
    # 批量执行路径（SF_BATCH_DIRS>1）只写 fused_results.jsonl，不追加分类
    # 记录 → 此处以 jsonl 为唯一事实源重建 fuzz_results/{cat}.txt（幂等）。
    try:
        _sync_fuzz_categories(fuzz_res, mut_root)
    except Exception as _e:
        print(f"[mutate] 分类文件重建失败: {_e}", flush=True)
    for api in PLANNED:
        d = os.path.join(mut_root, api.replace(".", "_"))
        if os.path.isdir(d) and _fused_done(d):
            STATE.mark_api(api, "mutate", "done")
        else:
            STATE.mark_api(api, "mutate", "failed")
    STATE.flush()
    STATE.set_counter("variants", n)
    results = {}
    for cat in ("success", "runerror", "runcrash", "timeout", "exception"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        results[cat] = sum(1 for _ in open(p, encoding="utf-8")) \
            if os.path.exists(p) else 0
    return {"variants": n, "results": results}


# ---------------------------------------------------------------------------
# SF-Direct 分叉阶段（RQ4：纯"语义分解重组"消融）：
# 前提 = SF 正常腿（同 leg）已完成 generate + mutate（组合种子 × 功能变体
# + AST 边界变异全部落盘，Phase B 的 wait_all 已回）。分叉逻辑（用户裁定）：
# SF 生成代码时提示词分两条路径——SF 路径带"重组后语义单元"（参数类型 +
# 功能交互），direct 路径去掉这两槽（参数类型->{}、功能交互->空），其余
# （init_code/语法约束/强制要求/断言策略/temperature=0）逐字一致。
# 由于去掉重组信息后同 API 各组合的 direct 提示词完全相同（温度 0 -> 逐字节
# 同码），每 API 只保留 1 个 direct 种子（落 api__c0_direct），与旧"公平
# direct"口径一致；随后对该种子做与 SF 完全相同的变异（功能变体 + AST
# 白名单边界变异，同成功门控/同参数上限）并独立执行、独立覆盖率：
#   fork 产生的 .coverage 数据文件（mtime >= fork 开始）移入
#   cov_parts_direct/ 并 merge 为 coverage_direct/（SF-Direct 臂用）；
#   主路径 cov_parts 保持 SF 数据（SF 臂用）。
# SF 主路径（api__cN）数据完全不受影响；分类文件仅重建主路径
# （fork 目录由 SF-Direct 报告腿单独汇总）。
# ---------------------------------------------------------------------------
def stage_direct_fork():
    import fused_fuzz
    import main as fuzz_main
    from mutation_counter import MutationCounter
    import generate as sf_generate
    from concurrent.futures import ThreadPoolExecutor, as_completed as _ac

    # fork 开始时间戳：覆盖率数据文件按 mtime 分叉（主路径 vs direct）
    fork_marker = os.path.join(LEG, ".dsh.fork")
    if not os.path.exists(fork_marker):
        with open(fork_marker, "w") as f:
            f.write("sf-direct fork enabled\n")
    fork_start = time.time()

    fuzz_res = _setup_fuzz_dirs()
    MutationCounter.get_instance().reset()
    if os.environ.get("SF_COV_DIR"):
        _install_measured_one_run()
    stall = int(config.get("sf_stall_timeout_s",
                           json.loads(os.environ.get("R2_OVERRIDES_JSON")
                                      or "{}")))
    fused_fuzz.start_progress_watchdog(threshold=stall, interval=60)

    mut_root = os.path.join(LEG, f"mutated_codes_{LIB}")
    ensure_dir(mut_root)
    # SF 主路径组合目录 -> 真实 API 名。用 stage_mutate 落盘的 dir_map.json
    # （key=api__cN 点号转下划线 -> value=真实带点 API 名）作权威映射，
    # 避免用目录名反推（下划线/点号混转会破坏 clip_grad 这类 API 名）。
    dir_map = {}
    _dm = os.path.join(LEG, "dir_map.json")
    if os.path.exists(_dm):
        try:
            dir_map = json.load(open(_dm, encoding="utf-8")) or {}
        except Exception:
            dir_map = {}
    sf_api_dirs = {}
    for _key, _api in dir_map.items():
        if not _key or _key.endswith("_direct"):
            continue
        sf_api_dirs.setdefault(_api, []).append(_key)
    if not sf_api_dirs:
        raise RuntimeError("SF 主路径变体目录为空（generate/mutate 未完成），"
                           "无法分叉 SF-Direct")
    _planned_set = set(PLANNED)
    t0 = time.time()

    _part_recs = _api_records(os.path.join(LEG, "partition.jsonl"))

    # ---- 1) 每 API 1 个 direct 种子（SF gen_prompt 去重组语义单元）----
    def _fork_api(api):
        d = os.path.join(mut_root, f"{api.replace('.', '_')}__c0_direct")
        ensure_dir(d)
        direct_seed = os.path.join(d, "0_seed.py")
        if os.path.exists(direct_seed):
            return True                    # 幂等
        rec = _part_recs.get(api) or {}
        code = sf_generate.llm_generate_code(
            api, rec.get("init_code", ""), {}, rec.get("constraints", ""),
            variant=0, direct_mode=True)
        if not code.strip():
            print(f"[fork] {api} direct 生成失败（无代码）", flush=True)
            return False
        with open(direct_seed, "w", encoding="utf-8") as f:
            f.write(code)
        return True

    n_ok = 0
    _todo = [a for a in sorted(sf_api_dirs) if a in _planned_set]
    with ThreadPoolExecutor(max_workers=int(config.get("sf_llm_workers") or 8)) as _ex:
        _futs = {_ex.submit(_fork_api, a): a for a in _todo}
        for _f in _ac(_futs):
            try:
                if _f.result():
                    n_ok += 1
            except Exception as e:
                print(f"[fork] 生成异常: {type(e).__name__}: {e}", flush=True)
    print(f"[fork] direct 种子 {n_ok}/{len(_todo)}（SF gen_prompt 去重组语义，"
          f"每 API 1 个）", flush=True)

    # ---- 2) 功能变体（与 SF 同逻辑；mirror/fctx/func2 -> __c0_direct）----
    seed_of = {}
    dirkey_of = {}
    for api in _todo:
        d0 = os.path.join(mut_root, f"{api.replace('.', '_')}__c0_direct")
        if os.path.isdir(d0) and os.path.exists(os.path.join(d0, "0_seed.py")):
            seed_of[api] = os.path.join(d0, "0_seed.py")
            dirkey_of[f"{api.replace('.', '_')}__c0_direct"] = api
    _materialize_functional(mut_root, seed_of, dirkey_of,
                            dir_suffix="__c0_direct")

    # ---- 3) AST 边界变异（白名单：输入点 API + 目标 API 参数；成功门控）----
    _ast_on = os.environ.get("SF_AST", "1") != "0"
    _ast_gate = os.environ.get("SF_AST_AFTER_SUCCESS", "1") != "0"
    _ast_prefix = os.environ.get("SF_AST_FILE_PREFIX", "zz") or ""
    _mw_seed = int(config.get("sf_mut_seed_workers") or 8)

    def _seed_success(out_dir):
        rp = os.path.join(out_dir, "fused_results.jsonl")
        if not os.path.exists(rp):
            return False
        st = None
        for line in open(rp, encoding="utf-8", errors="ignore"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("case") == 0:
                st = d.get("status")
        return st == "success"

    def _ast_pass_direct(key):
        out_dir = os.path.join(mut_root, key)
        api = dirkey_of.get(key)
        if not api:
            return
        try:
            if _ast_gate and not _seed_success(out_dir):
                return    # SF3 门控：direct 种子未正常运行 -> 不做 AST
            if _ast_prefix and any(
                    f.startswith(_ast_prefix) and f.endswith(".py")
                    for f in os.listdir(out_dir)):
                fused_fuzz.submit_fused(out_dir, fuzz_res)
                return
            code = open(os.path.join(out_dir, "0_seed.py"),
                        encoding="utf-8").read()
            # 目录名带 __c0_direct 后缀；mutate_and_save 的目标 API 提取
            # 已兼容（__c\d+(_direct)? 后缀剥离）
            fuzz_main.apiFuzz(f"{api}__c0_direct", code, LEG)
        except SyntaxError as e:
            print(f"[fork] 坏种子跳过 {key}: {e}", flush=True)
        except Exception as e:
            print(f"[fork] AST 处理失败跳过 {key}: "
                  f"{type(e).__name__}: {e}", flush=True)

    fork_keys = list(dirkey_of)
    if _ast_on:
        with ThreadPoolExecutor(max_workers=_mw_seed) as _sx2:
            _afuts = [_sx2.submit(_ast_pass_direct, k) for k in fork_keys]
            for _f in _ac(_afuts):
                try:
                    _f.result()
                except Exception:
                    pass
        fused_fuzz.wait_all()
    else:
        print("[fork] SF_AST=0：跳过 AST 边界变异", flush=True)

    # 兜底：未执行的 direct 目录补提交
    for name in sorted(os.listdir(mut_root)):
        d = os.path.join(mut_root, name)
        if (os.path.isdir(d) and name.endswith("_direct")
                and not os.path.exists(os.path.join(d, "__fused__.py"))):
            fused_fuzz.submit_fused(d, fuzz_res)
    fused_fuzz.wait_all()

    # 分类文件：只重建 SF 主路径（fork 的 *_direct 由 SF-Direct 腿汇总）
    try:
        _sync_fuzz_categories(fuzz_res, mut_root, exclude_suffix="_direct")
    except Exception as _e:
        print(f"[fork] 分类汇总失败（不影响主流程）: {_e}", flush=True)
    fused_fuzz.stop_progress_watchdog()

    # ---- 4) 覆盖率分叉：fork 的 .coverage 数据 -> cov_parts_direct
    # 只移动、不 merge（merge 会消费分片；SF-Direct 报告腿复制分片后
    # 由 driver 统一 merge 出 coverage.json）。SF 腿的 cov_parts 此时
    # 只剩 SF 主路径数据（driver 随后 merge 出 SF 覆盖率）。
    cov_parts = os.path.join(LEG, "cov_parts")
    n_direct = 0
    if os.path.isdir(cov_parts):
        direct_files = []
        for fn in os.listdir(cov_parts):
            if not fn.startswith(".coverage"):
                continue
            p = os.path.join(cov_parts, fn)
            try:
                if os.path.getmtime(p) >= fork_start - 2:
                    direct_files.append(p)
            except OSError:
                continue
        if direct_files:
            cov_direct_dir = os.path.join(LEG, "cov_parts_direct")
            ensure_dir(cov_direct_dir)
            for p in direct_files:
                try:
                    os.replace(p, os.path.join(cov_direct_dir,
                                               os.path.basename(p)))
                    n_direct += 1
                except OSError as e:
                    print(f"[fork] 覆盖率文件移动失败 {p}: {e}", flush=True)
    print(f"[fork] 完成: direct 种子 {n_ok} 个, 覆盖率文件 {n_direct} 个, "
          f"耗时 {round(time.time() - t0, 1)}s", flush=True)
    return {"fork_dirs": len(fork_keys), "direct_seeds": n_ok,
            "direct_cov_files": n_direct,
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# SF-Random（消融）：与 SF 相同的种子与变异点，仅把"语义边界取值"换成
# "按类型均匀随机取值"，并关闭 mirror/fctx/func2 等 LLM 语义变异维度。
# ---------------------------------------------------------------------------
def stage_mutate_random():
    """SF-Random 的 mutate 阶段。

    与 stage_mutate 的差异（仅此两点，其余完全一致：
    种子 walk/去重、AST 变异点收集、fused 执行、覆盖率、计数）：
      1) SF_MIRROR_MUTATE/SF_CTX_MUTATE/SF_FUNC2 置 0 —— 只保留
         AST 参数点变异，无 LLM 语义变体；
      2) mutation_utils.mutate_data 换成 r2methods.sf_random 的随机取值
         实现（同签名、同参数守卫、同"无意义类型跳过"）。
    """
    os.environ["SF_MIRROR_MUTATE"] = "0"
    os.environ["SF_CTX_MUTATE"] = "0"
    os.environ["SF_FUNC2"] = "0"
    import mutation_utils
    from r2methods import sf_random
    if not getattr(mutation_utils, "_R2_RANDOM_PATCHED", False):
        mutation_utils.mutate_data = sf_random.random_mutate_data
        mutation_utils._R2_RANDOM_PATCHED = True
        print("[mutate] SF-Random: 随机取值变异已安装"
              "（语义边界→随机采样；mirror/fctx/func2 关闭）", flush=True)
    return stage_mutate()


# ---------------------------------------------------------------------------
# no_recombine（SF-Direct，公平消融）：
# 与 SF 唯一差异 = 去掉"分解重组"的组合枚举。生成阶段原样复用 SF 自身的
# gen_prompt（src/generate.py），仅清空其中"组合后语义"两处（参数类型 ->
# {}，功能交互 -> 空）；init_code 与 SF 完全同法复刻（同一 _semantic_info
# 语义上下文 + 同一 generate_initial_code LLM 调用，temperature=0），
# 语法约束/生成重点/强制要求/断言策略均不变，每 API 生成 1 个核心语义
# （variant 0）种子；之后进入与 SF 相同的语义变异阶段。
# ---------------------------------------------------------------------------
def stage_direct_generate():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import partition as sf_partition
    import generate as sf_generate
    from recombine import param_value_lists
    from utils import generate_initial_code
    from step1_help import extract_enum_overrides

    seeds_dir = os.path.join(LEG, "seeds")
    ensure_dir(seeds_dir)
    sf_generate.RESULT_DIR = seeds_dir
    sf_generate.STATUS_FILE = os.path.join(seeds_dir, "fuzz_status.json")
    helps = {a: (r.get("help_msg") or "")
             for a, r in _api_records(os.path.join(LEG, "help.jsonl")).items()}
    extracts = _api_records(os.path.join(LEG, "extract.jsonl"))
    decomps = _api_records(os.path.join(LEG, "decompose.jsonl"))
    done = {a for a in PLANNED if STATE.api_done(a, "direct_generate")}
    todo = [a for a in PLANNED if a not in done]
    print(f"[direct] 待生成 {len(todo)} / 已有 {len(done)}"
          f"（SF gen_prompt + 空组合）", flush=True)

    def _one(api):
        t0 = time.time()
        sem = (extracts.get(api) or {}).get("semantics") or {}
        dec = dict(decomps.get(api) or {})
        # 与 SF partition 同口径：文档枚举覆盖 + 参数取值空间
        overrides = extract_enum_overrides(
            helps.get(api, ""), list((sem.get("param") or {}).keys()))
        if overrides:
            dec = {**dec, "param": {**(dec.get("param") or {}), **overrides}}
        param_vs = param_value_lists(sem, dec)
        # init_code 与 SF 完全同法复刻（同一语义上下文 + 同一 LLM 调用）
        init_code = ""
        try:
            init_code = generate_initial_code(
                api, sf_partition._semantic_info(api, sem, param_vs)) or ""
        except Exception as e:
            print(f"[direct] init_code 失败 {api}: {e}", flush=True)
        # SF gen_prompt：空组合（无组合后语义）+ 核心语义 variant 0；
        # direct_mode=True 显式锁定"参数类型/功能交互"两槽为空（SF-Direct
        # 消融口径：与 SF 提示词仅差重组后语义单元信息，其余逐字一致）
        code = sf_generate.llm_generate_code(
            api, init_code, {}, sem.get("syntax_constraint", ""),
            variant=0, direct_mode=True)
        if code.strip():
            sf_generate.save_code(code, api, 0)
        return api, code, time.time() - t0

    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=SFCFG.MAX_WORKERS) as ex:
        futs = {ex.submit(_one, a): a for a in todo}
        for fut in as_completed(futs):
            api, code, secs = fut.result()
            if code:
                STATE.mark_api(api, "direct_generate", "done",
                               seconds=round(secs, 1))
                MON.api(api, "direct_generate", "done", secs)
                n_ok += 1
            else:
                STATE.mark_api(api, "direct_generate", "failed")
                n_fail += 1
    for api in PLANNED:
        if api not in extracts:
            STATE.mark_api(api, "direct_generate", "failed",
                           reason="no_extract")
    STATE.flush()
    return {"generated": n_ok, "failed": n_fail}


# ---------------------------------------------------------------------------
# LLM 探活
# ---------------------------------------------------------------------------
def llm_alive():
    from global_config import chat_endpoint
    for attempt in range(3):
        try:
            r = chat_endpoint("qwen_80b",
                              [{"role": "user", "content": "ping"}],
                              timeout=15, max_tokens=8)
            if r and r.strip():
                return True
        except Exception:
            pass
        time.sleep(2 + attempt * 3)
    return False


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True)
    ap.add_argument("--lib", required=True,
                    choices=["pytorch", "tensorflow", "oneflow"])
    ap.add_argument("--mode", default="full",
                    choices=["full", "combos", "no_boundary", "no_recombine",
                           "random", "llm_direct"])
    ap.add_argument("--method", default="sf")
    return ap.parse_args()


def _install_hang_dumper():
    """诊断（2026-11-18 oneflow 挂起事故）：定期/按需全线程栈转储。

    * SIGUSR1 -> 立即把全部线程栈打到 stderr（进 worker 日志）；
    * 后台线程每 5 分钟自动转储一份到 <leg>/logs/hang_dump.txt。
    纯诊断，不改变任何执行行为。
    """
    try:
        import faulthandler as _fh
        import signal as _sig
        import threading as _th
        _fh.enable(file=sys.stderr)
        _fh.register(_sig.SIGUSR1, file=sys.stderr, all_threads=True)
        try:
            os.makedirs(os.path.join(LEG, "logs"), exist_ok=True)
            _dump_path = os.path.join(LEG, "logs", "hang_dump.txt")

            def _loop():
                while True:
                    time.sleep(300)
                    try:
                        with open(_dump_path, "a", encoding="utf-8") as f:
                            f.write(f"\n==== hang-dump "
                                    f"{time.strftime('%F %T')} ====\n")
                            _fh.dump_traceback(file=f, all_threads=True)
                    except Exception:
                        pass

            _th.Thread(target=_loop, daemon=True,
                       name="sf-hang-dumper").start()
        except Exception:
            pass
    except Exception:
        pass


def main():
    global ARGS, LEG, LIB, MODE, METHOD, STATE, MON, SOURCE, PLANNED, SFCFG
    global POISON_APIS
    ARGS = parse_args()
    LEG, LIB, MODE, METHOD = ARGS.leg, ARGS.lib, ARGS.mode, ARGS.method
    _install_hang_dumper()
    SOURCE = config.ENVS[LIB]["source"]
    ov = prepare_env()

    # import SF 模块（config 的路径必须在这里重定向）
    sys.path.insert(0, config.SF_SRC)
    import config as sf_config
    global SFCFG
    SFCFG = sf_config
    # SF 是本文方法：LLM 并发保持 8（可用 --set sf_llm_workers 调整）
    sf_config.MAX_WORKERS = int(config.get("sf_llm_workers", ov) or 8)
    import run as run_mod  # noqa: F401
    import step1_help, step2_extract, step3_decompose  # noqa: F401
    import companion as sf_companion  # noqa: F401
    import global_config  # noqa: F401

    PREFIX = {"pytorch": "pt", "tensorflow": "tf", "oneflow": "of"}[LIB]
    for kind in ("seed", "help", "extract", "decompose", "combos", "partition"):
        setattr(sf_config, f"{PREFIX.upper()}_{kind.upper()}",
                os.path.join(LEG, f"{kind}.jsonl"))
    sf_config.OUTPUT_DIR = LEG
    sf_config.TOTAL_APIS = {}
    sf_config.SAMPLE_LIMIT = None
    sf_config.MAX_PARTITIONS_PER_API = int(
        ov.get("max_partitions_per_api", 128))

    _patch_api_deadlines()
    # 清单加载：apis_planned.txt 优先；丢失时回退 apis_planned.json
    #（2026-11-18 TF-noB 事故：txt 被外部删除后重启 worker 读到空清单，
    #  把 26% 的部分执行误判为"完成"。json 由同一 write_selection 原子写，
    #  比 txt 更不易单独丢失；两者都在则行为不变。）
    _plan_txt = os.path.join(LEG, "apis_planned.txt")
    PLANNED = read_lines(_plan_txt)
    if not PLANNED:
        _plan_js = os.path.join(LEG, "apis_planned.json")
        if os.path.exists(_plan_js):
            try:
                _pj = load_json(_plan_js) or {}
                PLANNED = [str(a) for a in (_pj.get("apis") or [])]
                if PLANNED:
                    print(f"[main] 警告: {os.path.basename(_plan_txt)} 缺失/为空，"
                          f"已回退 {os.path.basename(_plan_js)} 读取 "
                          f"{len(PLANNED)} 个 API", flush=True)
            except Exception as e:
                print(f"[main] 警告: apis_planned.json 回退失败: {e}", flush=True)
    STATE = LegState(LEG, METHOD, LIB)
    MON = Monitor(LEG)
    stop_evt = threading.Event()
    heartbeat_thread(os.path.join(LEG, "heartbeat"), stop_evt)
    MON.event("note", msg=f"sf_worker start mode={MODE}",
              pid=os.getpid(), planned=len(PLANNED))

    def _flush_progress(phase):
        # 让监控进程看到阶段进度
        try:
            from r2core.util import save_json as _sj
            _sj(os.path.join(LEG, "progress.json"), {
                "method": METHOD, "lib": LIB, "phase": phase,
                "apis_planned": len(PLANNED),
                "stages": STATE.compact()["stages"],
                "globals": {k: v.get("status") for k, v in
                            STATE.data["globals"].items()},
                "counters": STATE.data["counters"],
                "updated_at": now_str(), "pid": os.getpid(),
            })
        except Exception:
            pass

    POISON_APIS = set()
    _paf = config.get("sf_poison_api_file", ov)
    if _paf and os.path.exists(str(_paf)):
        try:
            POISON_APIS = set(json.load(open(str(_paf), encoding="utf-8")))
        except Exception:
            POISON_APIS = set()
    if POISON_APIS:
        print(f"[llm_abl] 毒 API 生成跳过清单 {len(POISON_APIS)} 个", flush=True)

    try:
        if not llm_alive():
            print("[llm] 端点不可用，退出（已完成的阶段保持可续跑）",
                  file=sys.stderr, flush=True)
            STATE.mark_global("llm_probe", "failed")
            STATE.flush()
            return 3
        STATE.mark_global("llm_probe", "done")

        run_stage("help", stage_help)
        _flush_progress("help")
        if MODE == "llm_direct":
            # LLM_abl：API 模型(extract) + 文档(help) -> DeepSeek-v4-flash
            # 直生成 -> 同后端执行 + 覆盖率（无分解重组/无边界变异）
            run_stage("extract", stage_extract)
            _flush_progress("extract")
            if os.environ.get("SF_LLM_MATCH_VARIANTS") == "1":
                # match 模式：批量生成到 SF 同数目有效程序（追平变体数）
                run_stage("llm_match", stage_llm_match)
                _flush_progress("llm_match")
            else:
                run_stage("llm_generate", stage_llm_generate)
                _flush_progress("llm_generate")
                run_stage("execute", stage_llm_execute)
                _flush_progress("execute")
        elif MODE == "no_recombine":
            run_stage("extract", stage_extract)
            _flush_progress("extract")
            run_stage("decompose", stage_decompose)
            _flush_progress("decompose")
            run_stage("direct_generate", stage_direct_generate)
            _flush_progress("direct_generate")
            run_stage("mutate", stage_mutate)
            _flush_progress("mutate")
        else:
            run_stage("extract", stage_extract)
            _flush_progress("extract")
            run_stage("decompose", stage_decompose)
            _flush_progress("decompose")
            run_stage("combos", stage_combos)
            _flush_progress("combos")
            if MODE == "combos":
                MON.event("note", msg="combos-only done")
                return 0
            run_stage("partition", stage_partition)
            _flush_progress("partition")
            run_stage("generate", stage_generate)
            _flush_progress("generate")
            if MODE == "no_boundary":
                run_stage("mutate", stage_execute_seeds)
            elif MODE == "random":
                run_stage("mutate", stage_mutate_random)
            else:
                run_stage("mutate", stage_mutate)
            _flush_progress("mutate")
            # SF-Direct 分叉（RQ4）：SF 主路径（组合种子 + 功能变体 +
            # AST 边界变异）全部完成后，在同腿内分叉"去掉重组语义单元"的
            # direct 种子（SF gen_prompt 仅 参数类型/功能交互 两槽置空）+
            # 与 SF 完全相同的变异 + 独立覆盖率（cov_parts_direct ->
            # coverage_direct/）。SF 主路径数据不受影响。
            if MODE == "full" and int(os.environ.get("SF_DIRECT_FORK",
                                                     "0") or 0) == 1:
                run_stage("direct_fork", stage_direct_fork)
                _flush_progress("direct_fork")

        # 汇总产物计数
        mut_root = os.path.join(LEG, f"mutated_codes_{LIB}")
        n_mut = 0
        for base, _, fns in os.walk(mut_root):
            n_mut += sum(1 for fn in fns
                         if fn.endswith(".py") and fn != "__fused__.py")
        STATE.set_counter("variants", n_mut)
        STATE.mark_global("sf_pipeline", "done", variants=n_mut)
        STATE.flush()
        MON.event("note", msg="sf_worker done", variants=n_mut)
        return 0
    finally:
        stop_evt.set()
        try:
            STATE.flush()
        except Exception:
            pass
        MON.close()


if __name__ == "__main__":
    sys.exit(main())
