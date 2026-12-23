"""
线程资源管理器：监控并发线程/内存水位，fuzz 前做资源检查。

src_old/main.py 依赖本模块（原文件缺失，这里给出同接口的功能实现）。
"""

import logging
import threading
import time

import psutil

logger = logging.getLogger("sf.thread_manager")

# 资源阈值
MAX_THREAD_RATIO = 0.8       # 线程数超过 CPU 核数该比例时告警
MAX_MEMORY_PERCENT = 90.0    # 系统内存使用率超过该百分比视为资源不足


def check_resource_before_task() -> bool:
    """系统资源是否充足（内存使用率低于阈值）。"""
    try:
        mem = psutil.virtual_memory()
        return mem.percent < MAX_MEMORY_PERCENT
    except Exception as e:
        logger.warning(f"资源检查失败: {e}")
        return True


def log_resource_status():
    """记录当前 CPU / 内存 / 线程状态。"""
    try:
        mem = psutil.virtual_memory()
        proc = psutil.Process()
        logger.info(
            "资源状态: mem=%.1f%% (%.0fMB/%.0fMB), proc_threads=%d, proc_rss=%.0fMB",
            mem.percent, mem.used / 1024 / 1024, mem.total / 1024 / 1024,
            proc.num_threads(), proc.memory_info().rss / 1024 / 1024,
        )
    except Exception as e:
        logger.warning(f"资源状态记录失败: {e}")


class ThreadManager:
    """周期性记录资源状态的后台监控线程。"""

    def __init__(self, max_workers: int = 8, interval: int = 30):
        self.max_workers = max_workers
        self.interval = interval
        self._stop_event = threading.Event()
        self._thread = None

    def start_monitoring(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("线程监控已启动 (max_workers=%d)", self.max_workers)

    def stop_monitoring(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        logger.info("线程监控已停止")

    def _monitor_loop(self):
        while not self._stop_event.wait(self.interval):
            try:
                n_threads = threading.active_count()
                if n_threads > self.max_workers * 2:
                    logger.warning("活动线程数偏高: %d (max_workers=%d)",
                                   n_threads, self.max_workers)
                if not check_resource_before_task():
                    logger.warning("系统内存压力较高: %.1f%%",
                                   psutil.virtual_memory().percent)
            except Exception:
                pass


_managers = {}


def get_thread_manager(max_workers: int = 8) -> ThreadManager:
    """返回（按 worker 数缓存的）线程管理器单例。"""
    if max_workers not in _managers:
        _managers[max_workers] = ThreadManager(max_workers)
    return _managers[max_workers]
