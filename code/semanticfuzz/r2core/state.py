"""逐 API / 逐阶段断点状态。

结构（<leg>/state.json）::

    {
      "method": "sf", "lib": "pytorch", "created": ..., "updated": ...,
      "globals": {"prepare": {"status": "done", "seconds": 1.2},
                  "sf_pipeline": {...}},
      "apis": {"torch.abs": {"help": {"status": "done", ...},
                             "extract": {...}, ...}},
      "counters": {"programs": 1234}
    }

写盘节流（默认 2s 一次）+ 退出/阶段结束强制 flush，避免逐 API 原子写
放大 IO。所有阶段判定均为"幂等 + 可重入"。
"""

import os
import threading
import time

from .util import load_json, now_str, save_json


class LegState:
    def __init__(self, leg_dir, method, lib, flush_interval=2.0):
        self.path = os.path.join(leg_dir, "state.json")
        self.method = method
        self.lib = lib
        self.flush_interval = flush_interval
        self._lock = threading.RLock()
        self._last_flush = 0.0
        self._dirty = False
        self.data = load_json(self.path, None)
        if not isinstance(self.data, dict) or "apis" not in self.data:
            self.data = {
                "method": method, "lib": lib,
                "created": now_str(), "updated": now_str(),
                "globals": {}, "apis": {}, "counters": {},
            }
        self.data.setdefault("globals", {})
        self.data.setdefault("apis", {})
        self.data.setdefault("counters", {})

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    def flush(self, force=True):
        with self._lock:
            self.data["updated"] = now_str()
            save_json(self.path, self.data)
            self._last_flush = time.time()
            self._dirty = False

    def reload(self):
        """从磁盘重新加载（子进程写完 state.json 后，父进程需同步）。"""
        with self._lock:
            return self._reload_locked()

    def _reload_locked(self):
        data = load_json(self.path, None)
        if isinstance(data, dict) and "apis" in data:
            self.data = data
            self.data.setdefault("globals", {})
            self.data.setdefault("apis", {})
            self.data.setdefault("counters", {})
        return self.data

    def maybe_flush(self):
        with self._lock:
            if (self._dirty
                    and time.time() - self._last_flush >= self.flush_interval):
                self.flush()

    # ------------------------------------------------------------------
    # 全局阶段
    # ------------------------------------------------------------------
    def mark_global(self, stage, status="done", **info):
        with self._lock:
            rec = {"status": status, "t": now_str(), **info}
            self.data["globals"][stage] = rec
            self._dirty = True
        self.maybe_flush()

    def global_rec(self, stage):
        return (self.data.get("globals") or {}).get(stage)

    def global_done(self, stage):
        rec = self.global_rec(stage)
        return bool(rec and rec.get("status") == "done")

    # ------------------------------------------------------------------
    # 逐 API 阶段
    # ------------------------------------------------------------------
    def api_rec(self, api):
        return self.data["apis"].setdefault(api, {})

    def mark_api(self, api, stage, status="done", **info):
        with self._lock:
            rec = {"status": status, "t": now_str(), **info}
            self.api_rec(api)[stage] = rec
            self._dirty = True
        self.maybe_flush()

    def api_stage(self, api, stage):
        with self._lock:
            recs = self.data["apis"].get(api) or {}
            return recs.get(stage)

    def api_done(self, api, stage):
        rec = self.api_stage(api, stage)
        return bool(rec and rec.get("status") == "done")

    # ------------------------------------------------------------------
    # 计数 / 进度
    # ------------------------------------------------------------------
    def set_counter(self, key, value):
        with self._lock:
            self.data["counters"][key] = value
            self._dirty = True
        self.maybe_flush()

    def bump_counter(self, key, delta=1):
        with self._lock:
            self.data["counters"][key] = (self.data["counters"].get(key, 0)
                                          + delta)
            self._dirty = True
        self.maybe_flush()

    def counter(self, key, default=0):
        return self.data["counters"].get(key, default)

    def stage_counts(self, stage):
        done = failed = 0
        for recs in self.data["apis"].values():
            r = recs.get(stage)
            if not r:
                continue
            if r.get("status") == "done":
                done += 1
            elif r.get("status") in ("failed", "error"):
                failed += 1
        return {"done": done, "failed": failed}

    def compact(self):
        """给监控进程/status 命令的轻量进度快照。"""
        counts = {}
        for recs in list(self.data["apis"].values()):
            for stage, rec in list(recs.items()):
                c = counts.setdefault(stage, {"done": 0, "failed": 0})
                st = rec.get("status")
                if st == "done":
                    c["done"] += 1
                elif st in ("failed", "error"):
                    c["failed"] += 1
        with self._lock:
            return {
                "method": self.method, "lib": self.lib,
                "apis_tracked": len(self.data["apis"]),
                "stages": counts,
                "globals": {k: v.get("status") for k, v in
                            list((self.data.get("globals") or {}).items())},
                "counters": dict(self.data.get("counters") or {}),
                "updated": self.data.get("updated"),
            }
