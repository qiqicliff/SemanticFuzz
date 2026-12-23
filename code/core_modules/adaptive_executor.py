"""
自适应异步任务执行器：按内存压力动态调整并发度。

src_old/main.py 依赖本模块（原文件缺失，这里给出同接口的功能实现）。
任务列表为异步可调用对象（零参 async 函数）。
"""

import asyncio
import logging
import time

import psutil

logger = logging.getLogger("sf.adaptive_executor")

MEM_CHECK_INTERVAL = 5       # 内存检查间隔（秒）
MEM_PRESSURE_PERCENT = 85.0  # 触发降并发的内存使用率


class AdaptiveExecutor:
    def __init__(self, initial_max_workers: int = 8, min_workers: int = 1,
                 max_workers: int = 8):
        self.current_workers = max(1, min(initial_max_workers, max_workers))
        self.min_workers = max(1, min_workers)
        self.max_workers = max(self.min_workers, max_workers)
        self.completed = 0
        self.failed = 0
        self.total = 0
        self.start_time = None
        self.end_time = None

    def _memory_percent(self) -> float:
        try:
            return psutil.virtual_memory().percent
        except Exception:
            return 0.0

    def _maybe_shrink(self):
        """内存压力高时收缩并发度。"""
        if self._memory_percent() > MEM_PRESSURE_PERCENT:
            new_w = max(self.min_workers, self.current_workers - 1)
            if new_w != self.current_workers:
                logger.warning("内存压力 %.1f%%，并发 %d -> %d",
                               self._memory_percent(), self.current_workers, new_w)
                self.current_workers = new_w
            return True
        return False

    async def execute_tasks(self, tasks: list, progress_callback=None):
        """
        执行全部异步任务；内存压力高时自动降低并发。
        progress_callback(completed, total) 用于进度上报。
        """
        self.total = len(tasks)
        self.completed = 0
        self.failed = 0
        self.start_time = time.time()

        sem = asyncio.Semaphore(self.current_workers)
        last_check = time.time()

        async def _run_one(task_fn):
            nonlocal sem, last_check
            # 周期性内存检查与并发收缩
            now = time.time()
            if now - last_check > MEM_CHECK_INTERVAL:
                last_check = now
                if self._maybe_shrink():
                    sem = asyncio.Semaphore(self.current_workers)
            async with sem:
                try:
                    await task_fn()
                    self.completed += 1
                except MemoryError:
                    logger.error("任务因内存不足失败")
                    self.failed += 1
                except Exception as e:
                    logger.error("任务执行异常: %s", e)
                    self.failed += 1
                if progress_callback:
                    try:
                        progress_callback(self.completed, self.total)
                    except Exception:
                        pass

        await asyncio.gather(*[_run_one(t) for t in tasks])
        self.end_time = time.time()
        logger.info("执行完成: %d/%d 成功, %d 失败, 耗时 %.1fs",
                    self.completed, self.total, self.failed,
                    (self.end_time or self.start_time) - self.start_time)

    def get_status(self) -> dict:
        elapsed = (self.end_time or time.time()) - (self.start_time or time.time())
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "current_workers": self.current_workers,
            "elapsed_sec": round(elapsed, 2),
        }
