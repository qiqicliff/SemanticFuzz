"""通用工具：JSON/JSONL、原子写、内存信息、路径、时间格式化。"""

import hashlib
import json
import os
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# 时间 / 路径
# ---------------------------------------------------------------------------
def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def fmt_secs(sec):
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{sec / 60:.1f}m"
    return f"{sec / 3600:.2f}h"


def api_slug(api):
    """API 名 -> 目录安全名（保留点号，替换路径分隔符）。"""
    return str(api).replace("/", "_").replace("\\", "_").strip() or "_"


# ---------------------------------------------------------------------------
# JSON / JSONL
# ---------------------------------------------------------------------------
def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj, indent=2):
    """原子写：tmp + os.replace，避免中断留下半截 JSON。"""
    ensure_dir(os.path.dirname(path) or ".")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, obj):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path, errors_ok=True):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if not errors_ok:
                    raise
    return out


def iter_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def write_lines(path, lines):
    ensure_dir(os.path.dirname(path) or ".")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line).rstrip("\n") + "\n")
    os.replace(tmp, path)


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [l.strip() for l in f if l.strip()]


def count_lines(path):
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in f:
            n += 1
    return n


# ---------------------------------------------------------------------------
# 文件统计
# ---------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def list_py_files(root, exclude=("__fused__.py",)):
    """递归列出 .py（确定性排序），排除指定文件名。"""
    out = []
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for fn in sorted(files):
            if fn.endswith(".py") and fn not in exclude:
                out.append(os.path.join(base, fn))
    return out


def dir_size_mb(path):
    total = 0
    for base, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(base, fn))
            except OSError:
                pass
    return total / (1 << 20)


def hardlink_or_copy(src, dst):
    """优先硬链接（同盘零成本），失败退回复制；已存在则跳过。"""
    if os.path.exists(dst):
        return False
    ensure_dir(os.path.dirname(dst))
    try:
        os.link(src, dst)
        return True
    except OSError:
        import shutil
        try:
            shutil.copy2(src, dst)
            return True
        except OSError:
            return False


# ---------------------------------------------------------------------------
# 机器状态
# ---------------------------------------------------------------------------
def meminfo():
    """解析 /proc/meminfo -> 常用字段（MB）。"""
    vals = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    vals[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
    except OSError:
        pass
    total = vals.get("MemTotal", 0.0)
    avail = vals.get("MemAvailable", 0.0)
    return {
        "total_mb": round(total, 1),
        "available_mb": round(avail, 1),
        "used_mb": round(total - avail, 1),
        "swap_total_mb": round(vals.get("SwapTotal", 0.0), 1),
        "swap_free_mb": round(vals.get("SwapFree", 0.0), 1),
    }


def mem_available_mb():
    return meminfo()["available_mb"]


def loadavg():
    try:
        return [round(float(x), 2) for x in open("/proc/loadavg").read().split()[:3]]
    except Exception:
        return []


def proc_rss_mb(pid, recursive=False):
    """进程 RSS（MB）。recursive=True 时汇总子进程（psutil 可选）。"""
    if recursive:
        try:
            import psutil
            p = psutil.Process(pid)
            total = p.memory_info().rss
            for c in p.children(recursive=True):
                try:
                    total += c.memory_info().rss
                except Exception:
                    pass
            return total / (1 << 20)
        except Exception:
            pass
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# 子进程便捷函数
# ---------------------------------------------------------------------------
def run_capture(cmd, cwd=None, env=None, timeout=60):
    """简单同步执行（短命令：rsync/git/查询），返回 (rc, out)。"""
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return -124, f"timeout after {timeout}s"
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def python_has(python, modules=("coverage", "psutil", "openai")):
    code = ("import " + ", ".join(modules) + "; print('ok')")
    rc, out = run_capture([python, "-c", code], timeout=60)
    return rc == 0, out.strip()


def which_python_with(modules=("coverage", "psutil", "openai")):
    """优先 R2_ORCH_PYTHON，其次当前解释器，再尝试系统 python3。"""
    from . import config
    candidates = [os.environ.get("R2_ORCH_PYTHON"), config.ORCH_PYTHON,
                  sys.executable, "/usr/bin/python3"]
    seen = set()
    for c in candidates:
        if not c or c in seen or not os.path.exists(c):
            continue
        seen.add(c)
        ok, _ = python_has(c, modules)
        if ok:
            return c
    return None
