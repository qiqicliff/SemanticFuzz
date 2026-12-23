#!/usr/bin/env python
"""覆盖率回放子进程（在目标库环境里运行）。

设计要点（为什么不是 cov2 的"每程序一个进程"）：
  * 每个 batch 只付一次框架导入成本（torch ~5s / TF ~8s），批量 20-60 个程序；
  * **逐程序** start/stop/save coverage —— 一个程序段错误 / OOM 只丢当前程序，
    已保存分片不受影响；进程级死亡由父进程按 journal 续跑；
  * RLIMIT_AS 限制单进程虚拟内存，超大张量直接 MemoryError 而不是把机器拖死；
  * SIGALRM 管 Python 层超时；另有 watchdog 线程在 alarm 也杀不掉时
    os._exit(97)，父进程据此把当前程序记 timeout 并继续下一个。

用法（父进程 covrunner 调用）：
    python cov_child.py --prog-list list.json --start 0 --end 20 \
        --data-dir cov_parts --source <pkg dir> --journal journal.jsonl \
        --timeout 30 --as-gb 24 --api torch.abs --api-slug torch_abs --lib pytorch
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
import warnings


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def _set_limits(as_gb):
    if as_gb and as_gb > 0:
        try:
            import resource
            lim = int(as_gb) * (1 << 30)
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:
            pass


def _measure_import(lib, source, data_dir, slug, pid):
    """在 coverage 内完成框架首次导入并落盘。

    为什么需要它：多数 DL API 的实现是 C/C++，Python 层的覆盖率主要来自
    "import 框架时执行的模块级代码"。cov2/exp 的"每程序一个进程"口径天然
    包含 import 行；r2 为了速度按 batch 复用进程，因此每个 batch 显式测一次
    导入（并保持模块已导入，后续程序内的 import 是 no-op），union 与逐进程
    口径等价。必须在 coverage 之外先 import coverage 模块本身。
    """
    import coverage
    data_file = os.path.join(data_dir, f".coverage.{slug}.import.{pid}")
    cov = coverage.Coverage(data_file=data_file, source=[source],
                            config_file=False)
    status = "success"
    detail = ""
    try:
        cov.start()
        try:
            if lib == "pytorch":
                import torch  # noqa: F401
            elif lib == "tensorflow":
                import tensorflow as tf  # noqa: F401
                try:
                    tf.get_logger().setLevel("ERROR")
                except Exception:
                    pass
            elif lib == "oneflow":
                import oneflow  # noqa: F401
        except BaseException as e:
            status = "import_error"
            detail = f"{type(e).__name__}: {str(e)[:280]}"
    finally:
        try:
            cov.stop()
            cov.save()
        except Exception:
            pass
    return status, detail


def _preimport(lib):
    """在 coverage 之外导入框架，摊薄 batch 导入成本（与 cov2 口径一致）。"""
    try:
        if lib == "pytorch":
            import torch  # noqa: F401
        elif lib == "tensorflow":
            import tensorflow as tf  # noqa: F401
            try:
                tf.get_logger().setLevel("ERROR")
            except Exception:
                pass
        elif lib == "oneflow":
            import oneflow  # noqa: F401
    except Exception as e:
        print(f"[cov-child] 预导入 {lib} 失败: {type(e).__name__}: {e}",
              flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog-list", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--journal", required=True)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--as-gb", type=int, default=0)
    ap.add_argument("--api", default="")
    ap.add_argument("--api-slug", default="api")
    ap.add_argument("--lib", required=True)
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    _set_limits(args.as_gb)
    os.makedirs(args.data_dir, exist_ok=True)

    with open(args.prog_list, encoding="utf-8") as f:
        progs = json.load(f)
    end = min(args.end, len(progs))

    journal = open(args.journal, "a", encoding="utf-8", buffering=1)
    pid = os.getpid()

    def j(rec):
        rec.setdefault("api", args.api)
        rec.setdefault("pid", pid)
        journal.write(json.dumps(rec, ensure_ascii=False) + "\n")

    import coverage

    imp_status, imp_detail = _measure_import(
        args.lib, args.source, args.data_dir, args.api_slug, pid)
    if imp_status != "success":
        for i in range(args.start, end):
            j({"ev": "done", "i": i, "status": "import_error",
               "elapsed": 0, "detail": imp_detail or "import failed"})
        print("COVCHILD-IMPORT-FAIL", flush=True)
        return 0

    signal.signal(signal.SIGALRM, _on_alarm)
    source = args.source
    timeout = max(1, int(args.timeout))

    for i in range(args.start, end):
        prog = progs[i]
        t0 = time.time()
        j({"ev": "run", "i": i, "t": round(t0, 3), "prog": prog})

        # watchdog：alarm 都打断不了的 C 阻塞 -> 直接退出，父进程记 timeout
        def _hard_exit():
            try:
                j({"ev": "hard_exit", "i": i})
            except Exception:
                pass
            os._exit(97)
        watchdog = threading.Timer(timeout + 5, _hard_exit)
        watchdog.daemon = True
        watchdog.start()

        status, detail = "success", ""
        data_file = os.path.join(
            args.data_dir, f".coverage.{args.api_slug}.{pid}.{i}")
        cov = coverage.Coverage(data_file=data_file, source=[source],
                                config_file=False)
        try:
            signal.alarm(timeout)
            cov.start()
            try:
                with open(prog, "rb") as f:
                    code = compile(f.read(), prog, "exec")
                glb = {"__name__": "__main__", "__file__": prog,
                       "__builtins__": __builtins__}
                exec(code, glb)
            except _Timeout:
                status, detail = "timeout", f"timeout {timeout}s"
            except SystemExit as e:
                code_v = getattr(e, "code", 0)
                if code_v in (0, None):
                    status = "success"
                else:
                    status, detail = "exception", f"SystemExit({code_v})"
            except BaseException as e:
                status = "exception"
                detail = f"{type(e).__name__}: {str(e)[:280]}"
        except BaseException as e:
            status, detail = "exception", f"harness {type(e).__name__}: {e}"
        finally:
            try:
                signal.alarm(0)
            except Exception:
                pass
            watchdog.cancel()
            try:
                cov.stop()
                cov.save()
            except Exception:
                pass
            try:
                del cov
            except Exception:
                pass

        elapsed = round(time.time() - t0, 3)
        j({"ev": "done", "i": i, "status": status, "elapsed": elapsed,
           "detail": detail[:300]})
        if i % 5 == 0:
            import gc
            gc.collect()
    print(f"COVCHILD-DONE {args.start}:{end}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
