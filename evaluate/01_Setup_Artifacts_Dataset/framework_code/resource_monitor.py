"""
Resource monitor — periodically samples CPU and memory usage.

Runs a lightweight background thread that logs resource snapshots
and emits warnings when thresholds are exceeded.
"""

import os
import time
import threading
from typing import Optional

from .config import MONITOR_INTERVAL, MEMORY_WARNING_THRESHOLD_MB, CPU_WARNING_THRESHOLD
from .logger import app_logger, stats_logger

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class ResourceMonitor:
    """
    Background monitor for CPU and memory usage.

    Usage:
        monitor = ResourceMonitor()
        monitor.start()
        # ... do work ...
        monitor.stop()
    """

    def __init__(self, interval: float = MONITOR_INTERVAL):
        self._interval = interval
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._peak_memory_mb = 0.0
        self._peak_cpu = 0.0
        self._lock = threading.Lock()

    @property
    def peak_memory_mb(self) -> float:
        with self._lock:
            return self._peak_memory_mb

    @property
    def peak_cpu_percent(self) -> float:
        with self._lock:
            return self._peak_cpu

    def _sample(self) -> tuple:
        """Return (cpu_percent, memory_mb, memory_percent)."""
        if HAS_PSUTIL:
            cpu = psutil.cpu_percent(interval=0.5)
            mem = psutil.virtual_memory()
            process = psutil.Process(os.getpid())
            proc_mem_mb = process.memory_info().rss / (1024 * 1024)
            return cpu, proc_mem_mb, mem.percent
        else:
            # Fallback using /proc
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            kb = int(line.split()[1])
                            return 0.0, kb / 1024.0, 0.0
            except Exception:
                pass
            return 0.0, 0.0, 0.0

    def _run(self):
        while not self._stop_event.wait(self._interval):
            try:
                cpu, mem_mb, mem_pct = self._sample()
                with self._lock:
                    if mem_mb > self._peak_memory_mb:
                        self._peak_memory_mb = mem_mb
                    if cpu > self._peak_cpu:
                        self._peak_cpu = cpu

                stats_logger.resource(cpu, mem_mb, mem_pct)

                # Warnings
                total_mem_mb = (
                    psutil.virtual_memory().total / (1024 * 1024)
                    if HAS_PSUTIL else float("inf")
                )
                if mem_mb > total_mem_mb * MEMORY_WARNING_THRESHOLD_MB:
                    app_logger.warning(
                        f"High memory usage: {mem_mb:.0f}MB "
                        f"({mem_pct:.1f}%)"
                    )
                if cpu > CPU_WARNING_THRESHOLD * 100:
                    app_logger.warning(f"High CPU usage: {cpu:.1f}%")

            except Exception:
                pass  # never crash the monitor thread

    def start(self):
        if not HAS_PSUTIL:
            app_logger.warning("psutil not installed — resource monitoring disabled")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="resource-monitor")
        self._thread.start()
        app_logger.info("Resource monitor started")

    def stop(self) -> dict:
        """Stop monitoring and return peak usage summary."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        summary = {
            "peak_memory_mb": round(self.peak_memory_mb, 1),
            "peak_cpu_percent": round(self.peak_cpu_percent, 1),
        }
        app_logger.info(
            f"Resource monitor stopped — peak memory: {summary['peak_memory_mb']:.1f}MB, "
            f"peak CPU: {summary['peak_cpu_percent']:.1f}%"
        )
        return summary
