"""
融合变异执行器：把同一 API 的全部变体融进一个落盘的测试文件执行。

背景：逐变体子进程执行时，每个变体都要付一次 torch/tensorflow 导入
（10-20s），数百个变体的墙钟时间被导入成本支配。融合模式把一个变体
目录的全部变体嵌进单个 __fused__.py，进程内逐案 exec + try/except +
signal.alarm 截获结果——整个目录只付一次导入成本；不同 API 的融合文件
经全局线程池并行（fuzz_api 的并发闸门继续生效）。

与 fuzz_api.execute_script 四类统计的等价性：
    进程内未捕获异常  == 独立执行退出码 1  -> 不记录（killed）
    无异常            == 退出码 0          -> success.txt（同格式追加）
    signal.alarm 超时 == TimeoutExpired    -> timeout.txt
    进程级原生死亡    == 退出码 -6/-9/>=2  -> runerror.txt（该案），从下一案续跑
    子进程整体超时    == alarm 无法中断的 C 阻塞 -> timeout.txt（该案），续跑

落盘产物（每个变体目录内，供后续覆盖率阶段直接重新执行）：
    __fused__.py          融合测试代码（python3 __fused__.py START END 可续跑）
    fused_results.jsonl   每案 status/耗时/异常摘要（追加式）

开关：config.FUZZ_FUSED（默认开，环境变量 SF_FUZZ_FUSED=0 退回逐变体模式）。
"""

import base64
import glob
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import config
import companion
import fuzz_api
from logger import logger

HARNESS = "__fused__.py"
RESULTS = "fused_results.jsonl"

# 变体自包含执行：源码使用框架别名却缺 import 时前置补标准 import。
# 与对比实验的统一执行协议一致（TitanFuzz 程序同样补 import 后执行），
# 消除"缺 import 的假异常"，让程序进入真实 API 调用。SF_AUTO_IMPORT=0 关闭。
_AUTO_IMPORTS = (
    ("tensorflow", "tf", re.compile(r"\b(?:tf|keras)\s*\.")),
    ("torch", "torch", re.compile(r"\btorch\s*\.")),
    ("oneflow", "flow", re.compile(r"\b(?:flow|oneflow)\s*\.")),
)


def _ensure_imports(src: str) -> str:
    if os.environ.get("SF_AUTO_IMPORT", "1") == "0":
        return src
    for mod, alias, pat in _AUTO_IMPORTS:
        if not pat.search(src):
            continue
        if re.search(rf"^\s*(?:import|from)\s+{mod}\b", src, re.M):
            continue
        try:
            if importlib.util.find_spec(mod) is None:
                continue        # 目标环境无此库（如 torch240 无 tensorflow），不补
        except Exception:
            continue
        stmt = f"import {mod} as {alias}" if alias != mod else f"import {mod}"
        src = stmt + "\n" + src
    return src


def subprocess_cap():
    """单次融合子进程的墙钟硬上限（看门狗强制组杀）。

    正常情况一次子进程 = 一次库导入 + 若干快案；硬上限只兜住 C 层
    阻塞（alarm 无法中断）或 fork/exec 异常等罕见挂死，避免整批卡死。
    下限 300s：毒案（alarm 杀不掉的 C 阻塞）每次重试都要烧满这个帽，
    600s 时代 36 个 qat 目录把 16 工人坑到 17 目录/h。
    """
    return max(300, 60 + 2 * config.FUZZ_TIMEOUT)


def _wrap_as_limit(argv):
    """SF_CHILD_AS_GB 设置时给子进程套虚拟内存上限（ulimit -v）。

    巨型分配（qat/量化系曾有单进程 80G RSS）在限额下直接 MemoryError
    -> 案记 exception，不再吃满看门狗硬帽、不再冲击整机内存。用 sh 包一层
    而非 preexec_fn：后者在多线程驱动里 fork 不安全。exec 保持 PID，
    harness 的父进程监视与驱动组杀语义均不受影响。
    """
    raw = os.environ.get("SF_CHILD_AS_GB", "").strip()
    if not raw.isdigit() or int(raw) <= 0:
        return argv
    kb = int(raw) * (1 << 20)               # GB -> KB
    return ["/bin/sh", "-c", f"ulimit -v {kb}; exec \"$@\"", "--"] + argv


def _reap(proc, tries=6, per=10):
    """组杀后收割子进程；D 状态进程 SIGKILL 也无法中断。

    重试用满预算（约 60s）仍不退出则告警放行（进程由内核挂起在不可中断
    调用里，继续等只会拖死驱动线程）；返回码可能为 None。
    """
    for _ in range(tries):
        try:
            proc.wait(timeout=per)
            return proc.returncode
        except Exception:
            pass
    logger.warning(f"[fused] 子进程组杀后 {tries * per}s 仍未退出"
                   f"（疑似 D 状态），放弃收割 pid={proc.pid}")
    return proc.returncode


def _wait_progress_aware(proc, cap, progress_files, kill_fn):
    """进展感知等待：结果文件持续增长时延长截止，避免误杀在推进的毒案批次。

    - 有 progress_files：只要任一结果文件在 NO_PROG 窗口内增长就续命；
      连续 NO_PROG 秒无增长（或超过 ABS_MAX 绝对上限）才组杀。
    - 无 progress_files：退回旧的固定 cap 墙钟行为。
    返回 (returncode, killed_by_watchdog)。
    """
    NO_PROG = 600.0        # 10 分钟无结果增长 -> 判死
    if not progress_files:
        wd = threading.Timer(cap, kill_fn)
        wd.start()
        try:
            proc.wait(timeout=cap)
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            kill_fn()
            try:
                proc.wait(timeout=60)
            except Exception:
                pass
            return proc.returncode, True
        finally:
            wd.cancel()

    def _sz():
        tot = 0
        for p in progress_files:
            try:
                tot += os.path.getsize(p)
            except OSError:
                pass
        return tot
    ABS_MAX = cap * 6      # 绝对上限（4h @cap=2400），只兜失控
    last_sz = _sz()
    last_t = time.monotonic()
    start = last_t
    while True:
        try:
            proc.wait(timeout=10)
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        sz = _sz()
        if sz != last_sz:
            last_sz, last_t = sz, now
        if now - last_t > NO_PROG or now - start > ABS_MAX:
            kill_fn()
            try:
                proc.wait(timeout=60)
            except Exception:
                pass
            return proc.returncode, True


def _one_run_file(path, cap_mult=1, progress_files=None):
    """执行批处理文件（无 START/END 参数）：单进程顺序执行整批目录。

    与 _one_run 共用组杀看门狗、临时文件捕获与覆盖率伴随机制；
    cap_mult 按批次目录数放大子进程硬上限（否则大批次被误杀）。
    """
    return _one_run(path, None, None, cap_mult=cap_mult,
                    progress_files=progress_files)


def _one_run(fused, start=None, n=None, cap_mult=1, progress_files=None):
    """执行一次子进程 [start, n)，带组杀看门狗。

    返回 (returncode, watchdog_killed, stderr_tail)。子进程独立会话
    （start_new_session），超时/异常路径都保证组杀 + 收割，不留僵尸。

    stdout/stderr 落临时文件而非 PIPE：mutant 可能 fork 泄漏管道写端的
    孙进程，communicate() 等 EOF 会被永久卡住；proc.wait() 只等直接
    子进程，不受描述符继承影响。
    """
    holder = {"proc": None}

    def _kill():
        proc = holder["proc"]
        if proc is None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    cap = subprocess_cap() * max(1, int(cap_mult))
    killed = False
    out_f = err_f = None
    try:
        out_f = tempfile.TemporaryFile(mode="w+")
        err_f = tempfile.TemporaryFile(mode="w+")
        # 伴随监测（覆盖率）：SF_COV_DIR 启用时子进程套 coverage 并行
        # 模式（数据文件落 cov_data/，由伴随进程合并），未启用零开销
        cov_dir, cov_src = companion.coverage_cfg()
        base = [config.FUZZ_PYTHON]
        if cov_dir:
            base += ["-m", "coverage", "run", "--parallel-mode",
                     f"--source={cov_src}",
                     f"--data-file={os.path.join(cov_dir, '.coverage')}"]
        _extra = [] if start is None else [str(start), str(n)]
        proc = subprocess.Popen(
            _wrap_as_limit(base + [fused] + _extra),
            stdout=out_f, stderr=err_f, text=True,
            env=config.child_thread_env(),   # 线程预算：子进程线程总数 ≈ 核数
            start_new_session=True)
        holder["proc"] = proc
        try:
            rc, killed = _wait_progress_aware(proc, cap, progress_files, _kill)
        except Exception:
            _kill()
            rc = proc.returncode
        # 清掉 harness 可能遗留的孙进程（组内已无主，ESRCH 忽略）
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
    except Exception as e:              # Popen 自身异常（fork/exec 等）
        logger.warning(f"[fused] 子进程异常 (start={start}): {e}")
        return -9, True, repr(e)
    finally:
        touch_progress()               # 子进程有始有终即视为进展
        for f in (out_f, err_f):
            try:
                if f is not None:
                    f.close()
            except Exception:
                pass

FUSED_TEMPLATE = '''"""Fused mutants of {api} ({n} cases). Generated by fused_fuzz.py.

用法: python3 __fused__.py START END   # 执行第 [START, END) 个变体（可续跑）
"""
import base64
import json
import os
import signal
import sys
import threading
import time

CASES = json.loads(base64.b85decode('{payload}').decode("utf-8"))
ORDER = json.loads(base64.b85decode('{order}').decode("utf-8"))
OUT = {out_path!r}
START, END = int(sys.argv[1]), int(sys.argv[2])

_PPID0 = os.getppid()


def _watch_parent():
    """父进程死亡自退：驱动崩溃/看门狗硬退后，本进程若卡在 alarm 无法
    中断的 C 调用里将无人组杀，会永久占用内存与线程池（孤儿泄漏）。"""
    while True:
        time.sleep(5)
        if os.getppid() != _PPID0:
            os._exit(91)


threading.Thread(target=_watch_parent, daemon=True).start()


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


signal.signal(signal.SIGALRM, _on_alarm)

with open(OUT, "a", encoding="utf-8") as _f:
    for i in (ORDER if len(ORDER) == len(CASES) else list(range(len(CASES))))[START:END]:
        g = {{"__name__": "__fused_case__"}}
        t0 = time.time()
        status, detail = "success", ""
        signal.alarm({timeout})
        try:
            code = compile(CASES[i], "<mutant_%d>" % i, "exec")
            exec(code, g)
        except _Timeout:
            status, detail = "timeout", "Timeout"
        except BaseException as e:  # 等价独立执行时的退出码 1
            status, detail = "exception", ("%s: %s" % (type(e).__name__, e))[:200]
        finally:
            signal.alarm(0)
{inc_save}        _f.write(json.dumps({{"case": i, "status": status,
                              "elapsed": round(time.time() - t0, 3),
                              "detail": detail}}) + "\\n")
        _f.flush()
print("FUSED-DONE", START, END)
'''


def mutant_paths(api_dir: str):
    """变体源文件列表（排除融合文件自身，确定性排序）。"""
    return sorted(p for p in glob.glob(os.path.join(api_dir, "*.py"))
                  if os.path.basename(p) != HARNESS)


def _case_order(names):
    """执行序（case 索引列表）：z9_* 功能变体在前，其余按索引序。

    用户规则（功能先、参数/边界后）：同目录内先跑 z9_* 功能变体。顺序只
    改变执行次序，不改变 索引->文件 映射（索引 = 排序文件表中的位置），
    done 集与断点续跑语义不受影响。
    """
    n = len(names)
    return ([i for i in range(n) if names[i].startswith("z9_")]
            + [i for i in range(n) if not names[i].startswith("z9_")])


def build_fused(api_dir: str):
    """把目录内全部变体融成一个 __fused__.py；返回 (路径, 变体列表, 执行序)。"""
    paths = mutant_paths(api_dir)
    names = [os.path.basename(p) for p in paths]
    order = _case_order(names)
    cases = [_ensure_imports(open(p, encoding="utf-8").read()) for p in paths]
    payload = base64.b85encode(json.dumps(cases).encode("utf-8")).decode("ascii")
    order_payload = base64.b85encode(json.dumps(order).encode("utf-8")).decode("ascii")
    fused = os.path.join(api_dir, HARNESS)
    # 伴随监测（覆盖率）：逐案增量保存——SIGSEGV/SIGABRT 崩溃走不了
    # atexit，退出时保存会丢"上次保存以来的全部数据"；每案 save() 后
    # 崩溃只丢当前案（SF_COV_INCSAVE=1 开启）
    inc_save = ""
    if companion.inc_save_enabled():
        inc_save = (
            "        try:                        # 逐案增量保存覆盖率\n"
            "            import coverage as _cov\n"
            "            _cc = _cov.Coverage.current()\n"
            "            if _cc is not None:\n"
            "                _cc.save()\n"
            "        except Exception:\n"
            "            pass\n")
    with open(fused, "w", encoding="utf-8") as f:
        f.write(FUSED_TEMPLATE.format(
            api=os.path.basename(api_dir), n=len(cases), payload=payload,
            order=order_payload,
            out_path=os.path.join(api_dir, RESULTS),
            timeout=config.FUZZ_TIMEOUT, inc_save=inc_save))
    return fused, paths, order


def _record(result_dir, cat, path, tag):
    """与 fuzz_api.dump_data 同格式的分类记录（追加式）。"""
    fuzz_api.dump_data(f"{os.path.abspath(path)}{{{tag}}}",
                       os.path.join(result_dir, f"{cat}.txt"), "a")


_EXEC_POISON = None


def _poison_base(name: str) -> str:
    """目录名 -> API 基名：tf_abs__c12 -> tf_abs（剥离重组 combo 后缀）。
    一份毒清单即可通吃 nb(纯API)/direct(__c0)/基线(__c0..cN) 三腿命名。"""
    return re.sub(r"__c\d+$", "", name)


def _exec_poison():
    """执行级毒化 API 基名集合（SF_EXEC_POISON_FILE = JSON 目录 basename 列表）。

    反复僵死（整批被看门狗组杀）的 API 在此标记后跳过：其所有 combo 的
    案例全部写 poison_skip 记录（覆盖所有缺失 case 序号 → _fused_done 判
    完成，不再重烧），属"灵活舍弃"策略（用户 2026-11-18 裁定）的执行侧版本。
    加载时统一归一到 API 基名，匹配时按 _poison_base(目录名) 查。
    """
    global _EXEC_POISON
    if _EXEC_POISON is None:
        _EXEC_POISON = set()
        pf = os.environ.get("SF_EXEC_POISON_FILE")
        if pf and os.path.exists(pf):
            try:
                _EXEC_POISON = {_poison_base(x) for x in json.load(open(pf))}
            except Exception:
                _EXEC_POISON = set()
    return _EXEC_POISON


def _poison_skip_dir(api_dir: str):
    """给毒化目录写齐 poison_skip 记录（幂等），使其被判为完整。"""
    try:
        n_var = sum(1 for fn in os.listdir(api_dir)
                    if fn.endswith(".py") and fn != "__fused__.py")
        done = _done_case_indices(api_dir)
        rj = os.path.join(api_dir, RESULTS)
        with open(rj, "a", encoding="utf-8") as f:
            for i in range(n_var):
                if i not in done:
                    f.write(json.dumps({"case": i, "status": "poison_skip",
                                        "detail": "exec-poison (repeated hang)"})
                            + "\n")
        logger.warning(f"[fused] 毒化跳过 {os.path.basename(api_dir)}")
    except Exception:
        pass


def run_fused(api_dir: str, result_dir: str) -> dict:
    """执行融合文件，按原四类语义把记录追加到 result_dir，返回统计。"""
    if _poison_base(os.path.basename(api_dir)) in _exec_poison():
        _poison_skip_dir(api_dir)
        return {"success": 0, "runerror": 0, "runcrash": 0, "timeout": 0,
                "exception": 0, "cases": 0, "seconds": 0.0, "poison_skip": 1}
    fused, paths, order = build_fused(api_dir)
    n = len(paths)
    if n == 0:
        return {"success": 0, "runerror": 0, "runcrash": 0, "timeout": 0,
                "exception": 0, "cases": 0, "seconds": 0.0}
    rj = os.path.join(api_dir, RESULTS)
    if os.path.exists(rj):
        os.remove(rj)

    sem = fuzz_api._fuzz_semaphore()       # 与逐变体模式共用并发闸门
    t0 = time.time()
    results = {}                           # case idx -> (status, detail)
    start = 0
    n_cap_kills = 0                        # 连续硬上限击杀数（超时风暴退避）
    while start < n:
        if n_cap_kills:
            # 系统饱和时子进程齐卡 -> 齐被组杀 -> 立即重试只会再压上去。
            # 击杀后按连续次数指数退避（10/20/40/60s 封顶），释放闸门等待。
            time.sleep(min(60, 10 * n_cap_kills))
        sem.acquire()
        try:
            rc, proc_timeout, stderr = _one_run(fused, start, n)
        finally:
            sem.release()
        n_cap_kills = n_cap_kills + 1 if proc_timeout else 0
        if os.path.exists(rj):
            for line in open(rj, encoding="utf-8"):
                d = json.loads(line)
                results.setdefault(d["case"], (d["status"], d.get("detail", "")))
        todo = [p for p in range(start, n) if order[p] not in results]
        if not todo:
            break
        if rc == 1:                        # 融合文件自身崩溃（语法/编码等）
            raise RuntimeError(f"fused harness crashed: {fused}\n{stderr}")
        p = todo[0]                        # 首个未完成执行位置（其 case 索引 = order[p]）
        k = order[p]
        if proc_timeout:
            results[k] = ("timeout", "Timeout")
        else:
            results[k] = ("runerror", f"Error: returned {rc}")
        # 驱动代记的案必须同步落盘：harness 已被组杀，自己写不了这一案。
        # 若只留在内存，rj 永远缺一行 -> 断点判据判"未完成" -> 重启后整目录
        # 重头跑，毒案（qat 系 C 层阻塞）再次烧满硬帽，吞吐塌方（10-23 实测
        # 16 工人仅 17 目录/h 的根因）。
        try:
            with open(rj, "a", encoding="utf-8") as f:
                f.write(json.dumps({"case": k, "status": results[k][0],
                                    "elapsed": -1,
                                    "detail": results[k][1]}) + "\n")
        except OSError:
            pass
        logger.warning(f"[fused] 进程级死亡 (rc={rc}), 案 {k} 记 {results[k][0]}, "
                       f"从位置 {p + 1} 续跑: {api_dir}")
        start = p + 1
    elapsed = time.time() - t0

    counts = {"success": 0, "runerror": 0, "runcrash": 0, "timeout": 0,
              "exception": 0}
    for i, path in enumerate(paths):
        status, detail = results.get(i, ("exception", "missing"))
        counts[status] = counts.get(status, 0) + 1
        # 异常案也记录（runerror.txt）：API 覆盖口径需要"执行过"的证据；
        # 严格覆盖只认 success，runerror 供宽松口径与失败分析
        tag = {"success": "Success", "timeout": "Timeout"}.get(status, detail)
        _record(result_dir, status, path, tag)
    counts["cases"] = n
    counts["seconds"] = round(elapsed, 1)
    return counts


# ---------------------------------------------------------------------------
# 进展看门狗：全局无进展超过阈值时 os._exit(42)（由外层 supervisor 续跑）。
# 进程内线程一旦僵死无法从外部恢复，唯一可靠的自愈方式是整进程退出重来。
# ---------------------------------------------------------------------------
_LAST_PROGRESS = time.time()
_PROGRESS_LOCK = threading.Lock()
_WATCHDOG_ENABLED = True


def touch_progress():
    global _LAST_PROGRESS
    with _PROGRESS_LOCK:
        _LAST_PROGRESS = time.time()


def stop_progress_watchdog():
    """停用看门狗（变异阶段结束后调用；后续阶段无 touch 也允许长耗时）。"""
    global _WATCHDOG_ENABLED
    with _PROGRESS_LOCK:
        _WATCHDOG_ENABLED = False


def start_progress_watchdog(threshold: int = 900, interval: int = 60):
    """启动看门狗线程：threshold 秒无任何进展则硬退出（exit 42）。"""

    def _loop():
        while True:
            time.sleep(interval)
            with _PROGRESS_LOCK:
                if not _WATCHDOG_ENABLED:
                    return
                idle = time.time() - _LAST_PROGRESS
            if idle > threshold:
                logger.error(f"[fused] 全局 {idle:.0f}s 无进展，看门狗触发"
                             f"退出(42)，由外层 supervisor 断点续跑")
                sys.stdout.flush()
                os._exit(42)

    threading.Thread(target=_loop, daemon=True, name="fused-watchdog").start()




# ---------------------------------------------------------------------------
# 批次执行：K 个目录合并进一个进程（torch/tf 初始化与 coverage 启动摊薄 K 倍）
# ---------------------------------------------------------------------------
BATCH_TEMPLATE = '''"""Batch fused mutants (fork-per-case isolation): {n_dirs} dirs.

一个持久进程批量执行多个目录的变体：torch/tf 只初始化一次，
每案 fork 子进程执行 —— 崩溃/超时只影响单案，不拖垮整批。
用法: python3 {fname}
"""
import base64
import json
import os
import signal
import sys
import threading
import time

BATCHES = json.loads(base64.b85decode('{payload}').decode("utf-8"))

_PPID0 = os.getppid()


def _watch_parent():
    while True:
        time.sleep(5)
        if os.getppid() != _PPID0:
            os._exit(91)


threading.Thread(target=_watch_parent, daemon=True).start()

# 预导入框架（子进程 fork 后 COW 复用，不再重复初始化）
{preimport}

_PIN = {timeout}


def _run_one(code, case_id):
    """子进程内执行单案，返回后写结果行。"""
    g = {{"__name__": "__fused_case__"}}
    status, detail = "success", ""
    signal.alarm(_PIN)
    try:
        c = compile(code, "<mutant_%d>" % case_id, "exec")
        exec(c, g)
    except BaseException as e:
        status, detail = "exception", ("%s: %s" % (type(e).__name__, e))[:200]
    finally:
        signal.alarm(0)
    return status, detail


for _b in BATCHES:
    _cases = _b["cases"]
    _order = _b.get("order", list(range(len(_cases))))
    _done = set(_b["done"])
    for _i in _order:
        if _i in _done:
            continue
        _code = _cases[_i]
        _t0 = time.time()
        _pid = os.fork()
        if _pid == 0:
            # 子进程：执行单案 + 保存覆盖率 + 写结果
            _status, _detail = "success", ""
            try:
                _status, _detail = _run_one(_code, _i)
            finally:
                try:
{inc_save}                except Exception:
                    pass
            _line = json.dumps({{"case": _i, "status": _status,
                                 "elapsed": round(time.time() - _t0, 3),
                                 "detail": _detail}}) + "\\n"
            try:
                with open(_b["out"], "a", encoding="utf-8") as _f:
                    _f.write(_line)
            finally:
                os._exit(0)
        else:
            # 父进程：等子进程，超时则 kill 并记 timeout
            _alarmed = [False]

            def _on_al(signum, frame):
                _alarmed[0] = True
                try:
                    os.kill(_pid, signal.SIGKILL)
                except Exception:
                    pass

            _old = signal.signal(signal.SIGALRM, _on_al)
            signal.alarm(_PIN + 10)
            # 非阻塞轮询 waitpid：D 状态孙进程（SIGKILL 无效，常见于 C 层
            # 挂死如 TF dataset 迭代器）不能无限阻塞整批——_PIN+40s 后放弃
            # 该案记 timeout，继续下一案（旧实现阻塞 waitpid 会被 PEP 475
            # 重试卡死，整批烧满 2400s 看门狗硬帽）。
            _hdd = time.time() + _PIN + 40
            _st = 0
            while True:
                try:
                    _wpid, _st = os.waitpid(_pid, os.WNOHANG)
                except ChildProcessError:
                    _st = 0
                    break
                if _wpid == _pid:
                    break
                if _alarmed[0] and time.time() >= _hdd:
                    try:
                        os.kill(_pid, signal.SIGKILL)
                    except Exception:
                        pass
                    _st = -9
                    break
                time.sleep(0.5)
            signal.alarm(0)
            signal.signal(signal.SIGALRM, _old)
            if _alarmed[0]:
                _line = json.dumps({{"case": _i, "status": "timeout",
                                     "elapsed": round(time.time() - _t0, 3),
                                     "detail": "Timeout"}}) + "\\n"
                with open(_b["out"], "a", encoding="utf-8") as _f:
                    _f.write(_line)
            elif _st != 0 and _st != 256:
                # 子进程异常退出（段错误/abort 等）
                _line = json.dumps({{"case": _i, "status": "exception",
                                     "elapsed": round(time.time() - _t0, 3),
                                     "detail": "crash status=%d" % _st}}) + "\\n"
                with open(_b["out"], "a", encoding="utf-8") as _f:
                    _f.write(_line)
print("BATCH-DONE", len(BATCHES))
'''


# ---------------------------------------------------------------------------
# 跨 API 并行：mutate_and_save 逐 API 提交，调用方结束后 wait_all 收尾
# ---------------------------------------------------------------------------
_POOL = None
_FUTURES = []                           # (future, api_dir)
_LOCK = threading.RLock()               # 可重入：wait_all 持锁冲刷残批时 _pool()
                                         # 可能首次建池并再次取锁（普通 Lock 自死锁）


def _pool():
    global _POOL
    if _POOL is None:
        with _LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(
                    max_workers=config.FUZZ_MAX_WORKERS,
                    thread_name_prefix="fused")
    return _POOL



LIB_HINT = os.environ.get("SF_LIB_HINT", "pytorch")


def _done_case_indices(api_dir):
    """目录内已有结果的变体序号集合（批次执行的断点续跑）。"""
    rj = os.path.join(api_dir, RESULTS)
    done = set()
    if os.path.exists(rj):
        for line in open(rj, encoding="utf-8", errors="ignore"):
            try:
                done.add(json.loads(line)["case"])
            except Exception:
                continue
    return done


def run_batch(batch):
    """一批目录合并单进程执行：逐案超时隔离 + 一套 coverage 记录全覆盖。

    batch: [(api_dir, result_dir), ...]。返回 {api_dir: ok}。
    """
    try:
        payloads = []
        skipped = []
        for api_dir, result_dir in batch:
            if _poison_base(os.path.basename(api_dir)) in _exec_poison():
                _poison_skip_dir(api_dir)
                skipped.append(api_dir)
                continue
            fused, paths, _order = build_fused(api_dir)   # 写 __fused__.py 标记
            if not paths:
                continue
            code = [_ensure_imports(open(p, encoding="utf-8").read())
                    for p in paths]
            payloads.append({"out": os.path.join(api_dir, RESULTS),
                             "cases": code,
                             "order": _case_order([os.path.basename(p)
                                                    for p in paths]),
                             "done": sorted(_done_case_indices(api_dir))})
        if not payloads:
            return {}
        import base64
        payload = base64.b85encode(json.dumps(payloads).encode("utf-8")).decode("ascii")
        inc_save = "                    pass\n"   # 空实现（20 空格 = try 体缩进）
        if companion.inc_save_enabled():
            # 模板中 {inc_save} 位于 try: 体位置（模板自带 try/except 包裹）
            inc_save = ("                    import coverage as _cov\n"
                        "                    _cc = _cov.Coverage.current()\n"
                        "                    if _cc is not None:\n"
                        "                        _cc.save()\n")
        preimport = ("import torch  # 预导入：fork 后 COW 复用"
                     if LIB_HINT == "pytorch" else
                     "import tensorflow as __tf  # 预导入：fork 后 COW 复用")
        text = BATCH_TEMPLATE.format(
            n_dirs=len(payloads), fname="__batch__.py", payload=payload,
            timeout=config.FUZZ_TIMEOUT, inc_save=inc_save,
            preimport=preimport)
        path = tempfile.mktemp(suffix=".py", prefix="batch_fused_")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        sem = fuzz_api._fuzz_semaphore()
        t0 = time.time()
        sem.acquire()
        try:
            rc, killed, err = _one_run_file(
                path, cap_mult=len(payloads),
                progress_files=[p["out"] for p in payloads])
        finally:
            sem.release()
        try:
            os.unlink(path)
        except Exception:
            pass
        logger.info(f"[fused] batch {len(payloads)} dirs rc={rc} "
                    f"{time.time()-t0:.1f}s")
        ok = rc == 0
        return {d: ok for d, _ in
                [(p["out"].rsplit("/", 1)[0], None) for p in payloads]}
    except Exception as e:
        logger.warning(f"[fused] batch 失败: {type(e).__name__}: {e}")
        return {}


_BATCH_ACC = []   # (api_dir, result_dir) 累积，满 SF_BATCH_DIRS 后按批提交


_MEM_GATE_MB = int(os.environ.get("SF_MEM_GATE_MB") or 28000)
_MEM_GATE_MAX_WAIT_S = int(os.environ.get("SF_MEM_GATE_MAX_WAIT_S") or 1200)


def _mem_gate():
    """提交新 batch 前等待系统可用内存回到安全线以上。

    2026-11-20：与并行实验（每个 8-12 路 batch）共用 125GB 机器时，双方
    batch 叠加峰值 105-112GB 触发内核杀进程（杀最大进程树=本 worker），
    每次损失 20-60min 的启动扫描。此闸门按"当前可用内存"而非固定并发数
    控流：低内存时暂停摄入新 batch，在跑的 batch 继续；超时（默认 20min）
    放行，避免被并行实验长期占满时饿死。
    """
    if _MEM_GATE_MB <= 0:
        return
    try:
        import psutil
    except Exception:
        return
    t0 = time.time()
    while time.time() - t0 < _MEM_GATE_MAX_WAIT_S:
        try:
            avail_mb = psutil.virtual_memory().available / 1048576
        except Exception:
            return
        if avail_mb >= _MEM_GATE_MB:
            return
        time.sleep(2)
    logger.warning("[fused] 内存闸门等待 %.0fmin 未达标，放行",
                   _MEM_GATE_MAX_WAIT_S / 60)


def submit_fused(api_dir: str, result_dir: str):
    """异步提交一个 API 的融合执行。

    按批累积：每 K 个目录合成一个子进程执行（摊薄 torch 初始化与
    coverage 启动）；K 由 SF_BATCH_DIRS 控制（默认 8，1 即旧逐目录行为）。
    """
    touch_progress()
    k = int(os.environ.get("SF_BATCH_DIRS") or 8)
    if k <= 1:
        # 批次关闭（TF：fork 与 TF 线程池不兼容）→ 原逐目录子进程路径
        fut = _pool().submit(run_fused, api_dir, result_dir)
        with _LOCK:
            _FUTURES.append((fut, api_dir))
        return fut
    with _LOCK:
        _BATCH_ACC.append((api_dir, result_dir))
        if len(_BATCH_ACC) < max(1, k):
            return None
        batch = _BATCH_ACC[:]
        _BATCH_ACC.clear()
    _mem_gate()                     # 锁外等待：低内存时暂停摄入新 batch
    fut = _pool().submit(run_batch, batch)
    with _LOCK:
        _FUTURES.extend((fut, d) for d, _ in batch)
    return fut


def wait_all(per_future_timeout=None):
    """等待全部融合执行完成，返回 {api_dir: 是否完整完成}。

    单个 API 超时（默认 4 倍子进程硬上限）则放弃等待并记日志——其工作
    线程可能已僵死（池容量随之缩减，极端情况下批次整体不推进）；调用方
    对返回 False 的 API 不应标记完成，可从断点重做。
    """
    if per_future_timeout is None:
        per_future_timeout = 2 * subprocess_cap()
    with _LOCK:
        # 冲刷残批
        if _BATCH_ACC:
            batch = _BATCH_ACC[:]
            _BATCH_ACC.clear()
            fut = _pool().submit(run_batch, batch)
            _FUTURES.extend((fut, d) for d, _ in batch)
        futs, _FUTURES[:] = _FUTURES[:], []
    out = {}
    for fut, api_dir in futs:
        try:
            fut.result(timeout=per_future_timeout)
            out[api_dir] = True
        except Exception as e:
            logger.error(f"[fused] 放弃等待 (可能僵死) {api_dir}: {e}")
            out[api_dir] = False
        touch_progress()               # 每个 future 收尾均算进展
    return out
