"""受控子进程执行：内存准入、AS/RSS 双上限、组杀、心跳停滞判死。

为什么不用 plain subprocess.run：
  * 重进程（torch/tf 导入、覆盖率回放、LLM 生成自调试）必须按机器可用内存
    排队，否则多腿并发会把整机压入 swap（历史事故根因）；
  * 单个 API/程序可能一次吃到 80GB（大张量），必须能只看这一棵进程树并杀掉；
  * 某些 C 层阻塞无法被 signal.alarm 打断，只能由父进程按墙钟/心跳强制组杀。

对外只有一个 ``run()``；紧急 watcher 由 ``start_emergency_watcher()`` 启动。
"""

import os
import signal
import subprocess
import threading
import time

from . import config
from .util import (ensure_dir, mem_available_mb, now_str, proc_rss_mb)

_TRUE = {"1", "true", "yes", "on"}


class ExecResult:
    __slots__ = ("rc", "seconds", "reason", "rss_peak_mb", "log_path", "argv")

    def __init__(self, rc, seconds, reason="", rss_peak_mb=0.0, log_path="", argv=None):
        self.rc = rc
        self.seconds = seconds
        self.reason = reason
        self.rss_peak_mb = round(rss_peak_mb, 1)
        self.log_path = log_path
        self.argv = argv or []

    @property
    def ok(self):
        return self.rc == 0

    def __repr__(self):
        return (f"ExecResult(rc={self.rc}, {self.seconds:.1f}s, "
                f"reason={self.reason!r}, peak={self.rss_peak_mb}MB)")


# ---------------------------------------------------------------------------
# 子进程注册表（供紧急 watcher 统一组杀）
# ---------------------------------------------------------------------------
_REG = {}
_REG_LOCK = threading.Lock()


def _register(proc, label):
    with _REG_LOCK:
        _REG[proc.pid] = (proc, label)


def _unregister(pid):
    with _REG_LOCK:
        _REG.pop(pid, None)


def registered_pids():
    with _REG_LOCK:
        return list(_REG.keys())


def kill_group(proc, grace=10):
    """杀整棵进程树：先 SIGKILL 进程组，再兜底 kill 自身。"""
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=grace)
    except Exception:
        pass


def kill_all(reason="emergency"):
    """紧急停掉所有在册子进程（只杀这一棵，不碰别人）。"""
    t0 = time.time()
    pids = registered_pids()
    for pid in pids:
        with _REG_LOCK:
            item = _REG.get(pid)
        if not item:
            continue
        proc, label = item
        print(f"[mem-guard] 紧急终止 pid={pid} ({label}) reason={reason}",
              flush=True)
        kill_group(proc)
    return {"killed": len(pids), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 内存准入
# ---------------------------------------------------------------------------
class MemGateTimeout(RuntimeError):
    pass


def wait_for_memory(floor_mb, max_wait_s=3600, log=print):
    """等待 MemAvailable >= floor_mb；超时抛 MemGateTimeout。"""
    if not floor_mb or floor_mb <= 0:
        return True
    t0 = time.time()
    warned = False
    while True:
        avail = mem_available_mb()
        if avail >= floor_mb:
            if warned:
                log(f"[memgate] 可用 {avail:.0f}MB ≥ {floor_mb}MB，放行")
            return True
        if time.time() - t0 > max_wait_s:
            raise MemGateTimeout(
                f"内存准入等待 {max_wait_s}s 超时（可用 {avail:.0f}MB < "
                f"{floor_mb}MB）")
        if not warned:
            log(f"[memgate] 可用 {avail:.0f}MB < {floor_mb}MB，等待...")
            warned = True
        time.sleep(15)


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------
def _wrap_as_limit(argv, as_gb):
    """用 sh + ulimit -v 给子进程虚拟内存上限（exec 保持 PID）。"""
    if not as_gb or int(as_gb) <= 0:
        return list(argv)
    kb = int(as_gb) * (1 << 20)
    return ["/bin/sh", "-c", f"ulimit -v {kb}; exec \"$@\"", "--"] + list(argv)


def _env_with_threads(env, n_threads):
    env = dict(env)
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
            "TF_NUM_INTEROP_THREADS")
    for k in keys:
        env.setdefault(k, str(max(1, int(n_threads))))
    return env


def run(cmd, cwd=None, env=None, log_path=None, timeout=None,
        stall_timeout=None, heartbeat_path=None, mem_floor_mb=0,
        mem_wait_max_s=3600, rss_cap_mb=0, as_gb=0, poll=1.0,
        label="", log_header=True, thread_cap=None):
    """带内存/时间/停滞护栏地执行一个子进程。

    返回 ExecResult；rc 约定：
        0        正常
        -98      RSS 超上限被杀
        -124     墙钟超时被杀
        -125     心跳停滞被杀
    """
    if env is None:
        env = dict(os.environ)
    if thread_cap:
        env = _env_with_threads(env, thread_cap)
    argv = _wrap_as_limit(cmd, as_gb)
    log_fh = subprocess.DEVNULL
    if log_path:
        ensure_dir(os.path.dirname(log_path) or ".")
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        if log_header:
            log_fh.write(f"\n===== [{now_str()}] run: {' '.join(map(str, cmd))}\n")
            log_fh.write(f"      cwd={cwd} rss_cap={rss_cap_mb}MB "
                         f"as={as_gb}GB timeout={timeout}s label={label}\n")

    if mem_floor_mb and mem_floor_mb > 0:
        wait_for_memory(mem_floor_mb, mem_wait_max_s)

    t0 = time.time()
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env,
        stdout=log_fh, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True)
    _register(proc, label or "child")

    rss_peak = 0.0
    reason = ""
    rc = -1
    # 只认 spawn 之后写入的心跳：先删除陈旧心跳文件（上次运行的残留），
    # 否则停滞检测会读到旧 mtime 而把刚启动的子进程误判为 stalled 秒杀。
    hb_mtime = None
    if heartbeat_path and os.path.exists(heartbeat_path):
        try:
            os.unlink(heartbeat_path)
        except OSError:
            pass
    last_hb_check = time.time()

    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.time()
            rss = proc_rss_mb(proc.pid, recursive=True)
            rss_peak = max(rss_peak, rss)
            if rss_cap_mb and rss > rss_cap_mb:
                reason = f"rss {rss:.0f}MB > {rss_cap_mb}MB"
                kill_group(proc)
                break
            if timeout and now - t0 > timeout:
                reason = f"timeout {timeout}s"
                kill_group(proc)
                break
            if stall_timeout and heartbeat_path:
                if now - last_hb_check >= 20:
                    last_hb_check = now
                    try:
                        hb_mtime = os.path.getmtime(heartbeat_path)
                    except OSError:
                        pass
                if hb_mtime:
                    if now - hb_mtime > stall_timeout:
                        reason = f"stalled (heartbeat {now - hb_mtime:.0f}s)"
                        kill_group(proc)
                        break
                elif now - t0 > stall_timeout:
                    # 启动后超过完整 stall 窗口仍无任何心跳才判死
                    reason = f"stalled (no heartbeat {now - t0:.0f}s)"
                    kill_group(proc)
                    break
            time.sleep(poll)
        # 收尾：组内残余（孙进程）一并清掉
        if proc.poll() is None:
            kill_group(proc)
        rc = proc.returncode if proc.returncode is not None else -1
    finally:
        _unregister(proc.pid)
        try:
            if proc.poll() is None:
                kill_group(proc)
        except Exception:
            pass
        if log_path and log_fh is not subprocess.DEVNULL:
            try:
                log_fh.write(f"===== [{now_str()}] exit rc={rc} "
                             f"elapsed={time.time() - t0:.1f}s reason={reason!r}\n")
                log_fh.close()
            except Exception:
                pass

    seconds = time.time() - t0
    if reason.startswith("rss"):
        rc = -98
    elif reason.startswith("timeout"):
        rc = -124
    elif reason.startswith("stalled"):
        rc = -125
    return ExecResult(rc, seconds, reason, rss_peak, log_path or "", list(cmd))


# ---------------------------------------------------------------------------
# 紧急内存 watcher
# ---------------------------------------------------------------------------
class EmergencyWatcher(threading.Thread):
    """可用内存低于 critical_mb 时杀掉本实验所有在册子进程。

    只处理"已经失控"的极端情况；正常路径靠 MemGate + RSS cap。
    """

    def __init__(self, critical_mb=None, interval=10, on_event=None):
        super().__init__(daemon=True, name="r2-mem-watcher")
        self.critical_mb = (critical_mb if critical_mb is not None
                            else int(config.get("mem_critical_mb")))
        self.interval = interval
        self.on_event = on_event
        self.stop_flag = threading.Event()
        self.triggered = 0

    def run(self):
        while not self.stop_flag.wait(self.interval):
            avail = mem_available_mb()
            if avail < self.critical_mb and registered_pids():
                self.triggered += 1
                info = kill_all(f"MemAvailable {avail:.0f}MB < "
                                f"{self.critical_mb}MB")
                msg = (f"[mem-guard] 触发紧急停止: 可用 {avail:.0f}MB < "
                       f"{self.critical_mb}MB, killed={info['killed']}")
                print(msg, flush=True)
                if self.on_event:
                    try:
                        self.on_event("mem_emergency", avail_mb=avail,
                                      killed=info["killed"])
                    except Exception:
                        pass

    def stop(self):
        self.stop_flag.set()


def start_emergency_watcher(on_event=None):
    w = EmergencyWatcher(on_event=on_event)
    w.start()
    return w


# ---------------------------------------------------------------------------
# 文件锁（单腿/单方法互斥）
# ---------------------------------------------------------------------------
class FileLock:
    """flock 独占锁；拿不到立即返回 False（不阻塞）。"""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def acquire(self):
        import fcntl
        ensure_dir(os.path.dirname(self.path) or ".")
        self.fh = open(self.path, "a+")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.fh.seek(0)
            self.fh.truncate()
            self.fh.write(str(os.getpid()))
            self.fh.flush()
            return True
        except OSError:
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None
            return False

    def release(self):
        import fcntl
        if self.fh is not None:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()
            except Exception:
                pass
            self.fh = None
