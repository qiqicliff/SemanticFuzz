"""覆盖率回放调度器（父进程侧）。

职责：
  1. 把各方法的程序目录整理成稳定的 per-API 程序清单（写盘一次，可续跑）；
  2. 用固定并发 + 内存准入运行 cov_child.py（每批只导入一次框架）；
  3. 逐程序 journal 续跑：子进程崩溃/超时只损失当前程序，父进程记状态后
     从下一个程序继续；
  4. 汇总 per-API success/exception/timeout/crash，给出 API 覆盖口径。

产物（<leg>/）：
    coverage/lists/<api_slug>.json    稳定程序清单（索引即 journal 的 i）
    coverage/journal.jsonl            逐程序执行日志（append-only）
    coverage/status.json              逐 API 统计 + 总量
    cov_parts/.coverage.*             逐程序 coverage 分片（monitor 合并）
"""

import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config
from . import proc, resources
from .util import (append_jsonl, api_slug, ensure_dir, list_py_files, load_json,
                   now_str, save_json)


class CoverageRunner:
    def __init__(self, leg_dir, lib, state=None, monitor=None, overrides=None,
                 log_dir=None, progress_cb=None):
        self.leg_dir = leg_dir
        self.lib = lib
        self.state = state
        self.monitor = monitor
        self.ov = overrides or {}
        self.log_dir = log_dir or os.path.join(leg_dir, "logs")
        self.cov_dir = os.path.join(leg_dir, "coverage")
        self.parts_dir = os.path.join(leg_dir, "cov_parts")
        self.lists_dir = os.path.join(self.cov_dir, "lists")
        self.journal = os.path.join(self.cov_dir, "journal.jsonl")
        self.progress_cb = progress_cb
        ensure_dir(self.cov_dir)
        ensure_dir(self.parts_dir)
        ensure_dir(self.lists_dir)
        ensure_dir(self.log_dir)
        ensure_dir(os.path.join(leg_dir, "tmp"))
        self.env = config.env_for(lib)
        w, plan = resources.cov_workers_plan(self.ov)
        self.workers = max(1, w)
        self.plan = plan
        print(f"[cov] {plan}", flush=True)
        self.batch = int(config.get("cov_batch", self.ov))
        self.timeout = int(config.get("cov_program_timeout_s", self.ov))
        self.slack = int(config.get("cov_batch_slack_s", self.ov))
        self.rss_cap = int(config.get("cov_rss_cap_mb", self.ov))
        self.as_gb = int(config.get("child_as_gb", self.ov))
        self.max_per_api = int(config.get("cov_max_per_api", self.ov))
        self._lock = threading.Lock()
        self._done = {}          # api -> set(i)
        self._status = {}        # (api, i) -> status
        self._joff = 0
        self._program_map = {}
        self._load_journal()

    # ------------------------------------------------------------------
    # journal
    # ------------------------------------------------------------------
    def _load_journal(self):
        if not os.path.exists(self.journal):
            return
        with open(self.journal, "rb") as f:
            for raw in f:
                self._absorb_line(raw.decode("utf-8", "replace"))
            self._joff = f.tell()

    def _absorb_line(self, line):
        line = line.strip()
        if not line:
            return
        try:
            rec = json.loads(line)
        except Exception:
            return
        if rec.get("ev") != "done":
            return
        api = rec.get("api")
        i = rec.get("i")
        if api is None or i is None:
            return
        self._done.setdefault(api, set()).add(int(i))
        self._status[(api, int(i))] = rec.get("status", "unknown")

    def _refresh(self):
        """读取 journal 新增行（多线程串行化）。"""
        with self._lock:
            if not os.path.exists(self.journal):
                return
            with open(self.journal, "rb") as f:
                f.seek(self._joff)
                for raw in f:
                    self._absorb_line(raw.decode("utf-8", "replace"))
                self._joff = f.tell()

    # ------------------------------------------------------------------
    # 程序清单
    # ------------------------------------------------------------------
    def prepare(self, program_map, rebuild=False):
        """program_map: {api: [程序绝对路径]} -> 写稳定清单。

        每个 API 的程序按路径排序；cap>0 时截断（统一协议）。清单一旦写入
        默认复用，保证 journal 索引跨重启稳定。
        """
        self._program_map = {}
        for api, paths in program_map.items():
            if not paths:
                continue
            paths = sorted(paths)
            if self.max_per_api and self.max_per_api > 0:
                paths = paths[:self.max_per_api]
            api_dir = os.path.join(self.lists_dir, api_slug(api) + ".json")
            if rebuild or not os.path.exists(api_dir):
                save_json(api_dir, paths)
            else:
                saved = load_json(api_dir, [])
                # 生成阶段已结束，清单应稳定；若外部追加了程序则只在
                # rebuild 时生效（避免索引漂移）
                paths = saved or paths
            self._program_map[api] = paths
        return self._program_map

    def program_counts(self):
        return {api: len(p) for api, p in self._program_map.items()}

    def done_count(self):
        """已完成程序数（tqdm 实时进度用）。"""
        with self._lock:
            return sum(len(v) for v in self._done.values())

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def _child_cmd(self, api, start, end, listfile):
        return [
            self.env["python"], os.path.join(os.path.dirname(__file__),
                                             "cov_child.py"),
            "--prog-list", listfile, "--start", str(start), "--end", str(end),
            "--data-dir", self.parts_dir, "--source", self.env["source"],
            "--journal", self.journal, "--timeout", str(self.timeout),
            "--as-gb", str(self.as_gb), "--api", api,
            "--api-slug", api_slug(api), "--lib", self.lib,
        ]

    def _child_env(self):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""     # 覆盖率回放只用 CPU，省显存也稳定
        env["PYTHONWARNINGS"] = "ignore"
        env["PYTHONHASHSEED"] = "0"
        if self.lib == "tensorflow":
            env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["R2_COV_CHILD"] = "1"
        env["PYTHONPATH"] = (os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))) + os.pathsep +
            env.get("PYTHONPATH", ""))
        return env

    def _run_chunk(self, api, listfile, start, end):
        """执行 [start,end)，遇到进程级死亡则记一笔并继续。"""
        cur = start
        crashes = 0
        n_threads = max(1, (os.cpu_count() or 8) // max(1, self.workers))
        while cur < end:
            cmd = self._child_cmd(api, cur, end, listfile)
            log_path = os.path.join(self.log_dir,
                                    f"cov_{api_slug(api)}.log")
            batch_slack = self.slack + (end - cur) * (self.timeout + 15)
            tmp_cwd = tempfile.mkdtemp(prefix="r2cov_",
                                       dir=os.path.join(self.leg_dir, "tmp"))
            try:
                res = proc.run(
                    cmd, cwd=tmp_cwd, env=self._child_env(),
                    log_path=log_path,
                    timeout=batch_slack,
                    rss_cap_mb=self.rss_cap,
                    as_gb=0,             # AS 上限在 cov_child 内部设置
                    mem_floor_mb=0,      # 准入由 driver 统一控制
                    poll=1.0,
                    label=f"cov/{api}",
                    thread_cap=n_threads)
            finally:
                shutil.rmtree(tmp_cwd, ignore_errors=True)
            self._refresh()
            pending = [i for i in range(cur, end)
                       if i not in self._done.get(api, ())]
            if not pending:
                break
            first = pending[0]
            if res.rc == 97 or res.rc in (-124,):
                status = "timeout"
            elif res.rc == -98:
                status = "crash"
            else:
                status = "crash"
            detail = (f"child rc={res.rc} reason={res.reason} "
                      f"elapsed={res.seconds:.0f}s peak={res.rss_peak_mb}MB")
            append_jsonl(self.journal, {
                "api": api, "i": first, "ev": "done", "status": status,
                "elapsed": -1, "detail": detail[:300],
                "synthetic": True, "t": now_str()})
            self._refresh()
            crashes += 1
            if self.monitor:
                self.monitor.api(api, "coverage_program", status=status,
                                 seconds=0)
            cur = first + 1
            # 连续崩溃时缩小批次，尽快越过毒程序
            if crashes >= 3 and cur < end:
                end = min(end, cur + 1)
        return {"api": api, "start": start, "end": end, "crashes": crashes}

    def collect(self, rebuild_lists=False):
        """执行全部未完成的程序；返回汇总。"""
        t0 = time.time()
        tasks = []
        for api, paths in self._program_map.items():
            listfile = os.path.join(self.lists_dir, api_slug(api) + ".json")
            done = self._done.get(api, set())
            todo = [i for i in range(len(paths)) if i not in done]
            if not todo:
                continue
            # 按索引连续切 batch（保留与清单顺序一致的稳定语义）
            i = 0
            while i < len(todo):
                start = todo[i]
                j = i + 1
                while (j < len(todo) and todo[j] == todo[j - 1] + 1
                       and (j - i) < self.batch):
                    j += 1
                tasks.append((api, listfile, start, todo[j - 1] + 1))
                i = j
        total_progs = sum(len(p) for p in self._program_map.values())
        done_progs = sum(len(v) for v in self._done.values())
        print(f"[cov] {self.lib}: {len(self._program_map)} API, "
              f"{total_progs} 程序, 已完成 {done_progs}, 待跑 {len(tasks)} 批 "
              f"(workers={self.workers}, batch={self.batch})", flush=True)
        if tasks:
            with ThreadPoolExecutor(max_workers=self.workers,
                                    thread_name_prefix="cov") as ex:
                futs = {ex.submit(self._run_chunk, api, lf, s, e): (api, s, e)
                        for api, lf, s, e in tasks}
                for fut in as_completed(futs):
                    api, s, e = futs[fut]
                    try:
                        fut.result()
                    except Exception as ex_:
                        print(f"[cov] 批异常 {api}[{s}:{e}]: {ex_}", flush=True)
                    if self.progress_cb:
                        try:
                            self.progress_cb(self.summary(partial=True))
                        except Exception:
                            pass
        summary = self.summary()
        summary["seconds"] = round(time.time() - t0, 1)
        save_json(os.path.join(self.cov_dir, "status.json"), summary)
        return summary

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    def summary(self, partial=False):
        per_api = {}
        totals = {"success": 0, "exception": 0, "timeout": 0, "crash": 0,
                  "import_error": 0, "unknown": 0}
        for api, paths in self._program_map.items():
            counts = dict.fromkeys(totals, 0)
            for i in range(len(paths)):
                st = self._status.get((api, i))
                if st is None:
                    continue
                counts[st] = counts.get(st, 0) + 1
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + v
            per_api[api] = {
                "programs": len(paths),
                "executed": sum(counts.values()),
                "success": counts["success"],
                "exception": counts["exception"],
                "timeout": counts["timeout"],
                "crash": counts["crash"],
                "import_error": counts["import_error"],
            }
        api_strict = sum(1 for v in per_api.values() if v["success"] > 0)
        api_loose = sum(1 for v in per_api.values()
                        if v["success"] + v["exception"] > 0)
        return {
            "lib": self.lib,
            "workers": self.workers,
            "apis": len(per_api),
            "programs": sum(v["programs"] for v in per_api.values()),
            "executed": sum(v["executed"] for v in per_api.values()),
            "api_strict": api_strict,
            "api_loose": api_loose,
            "totals": totals,
            "per_api": per_api,
            "partial": partial,
            "updated": now_str(),
        }


def build_program_map(api_dirs, import_line="", exclude=("__fused__.py",)):
    """{api: dir} -> {api: [py...]}；目录可含多层。

    api_dirs 的值可以是单个目录或目录列表。
    """
    out = {}
    for api, dirs in api_dirs.items():
        if isinstance(dirs, str):
            dirs = [dirs]
        paths = []
        for d in dirs:
            if not d or not os.path.isdir(d):
                continue
            paths.extend(list_py_files(d, exclude=exclude))
        if paths:
            out[api] = paths
    return out
