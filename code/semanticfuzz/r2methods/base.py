"""方法驱动公共骨架：腿目录、状态、监控、进度、结果落盘。"""

import hashlib
import json
import os
import time

from r2core import config, proc
from r2core.dataset import Dataset, load_selection, write_selection
from r2core.monitor import Monitor, merge_coverage
from r2core.state import LegState
from r2core.util import (ensure_dir, fmt_secs, load_json, now_str, save_json)


class Leg:
    def __init__(self, method, lib, work_root=None, overrides=None, tag=None):
        self.method = method
        self.lib = lib
        self.info = config.check_method_lib(method, lib)
        self.label = self.info["label"]
        self.overrides = overrides or {}
        self.tag = tag or ""
        self.work_root = work_root or config.WORK_ROOT
        self.dir = config.leg_dir(method, lib, self.work_root, self.tag)
        self.logs = ensure_dir(os.path.join(self.dir, "logs"))
        self.tmp = ensure_dir(os.path.join(self.dir, "tmp"))
        self.programs = os.path.join(self.dir, "programs")
        self.cov_parts = ensure_dir(os.path.join(self.dir, "cov_parts"))
        self.cov_dir = ensure_dir(os.path.join(self.dir, "coverage"))
        self.run_dir = os.path.join(self.dir, "run")
        self.result_path = os.path.join(self.dir, "result.json")
        self.manifest_path = os.path.join(self.dir, "manifest.json")
        self.progress_path = os.path.join(self.dir, "progress.json")
        self.lock_path = os.path.join(self.dir, ".lock")
        self.started = time.time()
        self.started_str = now_str()
        self.log_fh = None
        self.state = LegState(self.dir, method, lib)
        self.monitor = Monitor(self.dir)
        self.apis = []
        self.env = config.env_for(lib)
        self.pbar = None                 # cmd_run 注入 LiveProgress

    # ------------------------------------------------------------------
    # 配置 / 环境
    # ------------------------------------------------------------------
    def cfg(self, key):
        return config.get(key, self.overrides)

    def lib_python(self):
        return self.env["python"]

    @property
    def cuda_free_env(self):
        """覆盖率/纯 CPU 执行环境：隐藏 GPU，避免显存抢占。"""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["PYTHONWARNINGS"] = "ignore"
        return env

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def log(self, msg):
        line = f"[{now_str()}] {msg}"
        print(line, flush=True)
        try:
            if self.log_fh is None:
                self.log_fh = open(os.path.join(self.logs, "main.log"), "a",
                                   encoding="utf-8", buffering=1)
            self.log_fh.write(line + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------
    # 准备
    # ------------------------------------------------------------------
    def prepare(self, limit=None, sample=None, apis_file=None, universe=None,
                force=False, explicit_apis=None, extra_manifest=None):
        """选择 API 并落盘；universe 用于方法固有限制（如 FreeFuzz 交集）。"""
        ds = Dataset(self.lib)
        if explicit_apis is not None:
            apis = list(explicit_apis)
        else:
            apis = ds.select(limit=limit, sample=sample, apis_file=apis_file)
        skipped = []
        if universe:
            from r2core.dataset import intersect_selection
            apis, skipped = intersect_selection(apis, universe)
        if not apis:
            raise SystemExit(f"[{self.method}/{self.lib}] 选择后 API 为空")
        if force:
            # 只清状态/进度，不删已生成产物（安全）
            self.state = LegState(self.dir, self.method, self.lib)
        write_selection(self.dir, apis, ds.meta())
        self.apis = apis
        fp_src = json.dumps(
            {k: config.get(k, self.overrides) for k in config.DEFAULTS},
            sort_keys=True, default=str)
        fingerprint = hashlib.sha256(
            (fp_src + f"|{self.method}|{self.lib}").encode()).hexdigest()[:16]
        old_manifest = load_json(self.manifest_path, {}) or {}
        if (old_manifest.get("config_fingerprint")
                and old_manifest["config_fingerprint"] != fingerprint):
            self.log("[WARN] 本腿已有实验的配置指纹与当前不一致 "
                     f"({old_manifest['config_fingerprint']} -> {fingerprint})！"
                     "混跑会得到不可比的配置组合；建议 --fresh 重跑该腿。")
        manifest = {
            "method": self.method, "label": self.label, "lib": self.lib,
            "tag": self.tag, "dir": self.dir,
            "started": self.started_str,
            "started_ts": self.started,
            "dataset": ds.meta(),
            "limit": limit, "sample": sample, "apis_file": apis_file,
            "universe_skipped": len(skipped),
            "apis_planned": len(apis),
            "env_python": self.lib_python(),
            "coverage_source": self.env["source"],
            "llm": config.LLM,
            "overrides": self.overrides,
            "config_fingerprint": fingerprint,
            "cwd": os.getcwd(),
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        save_json(self.manifest_path, manifest)
        if skipped:
            self.log(f"[prepare] {len(skipped)} 个 API 不在 {self.method} 的"
                     f"可测宇宙内（如 {skipped[:3]}），已剔除")
        self.log(f"[prepare] {self.lib}: 计划 {len(apis)} 个 API -> {self.dir}")
        return apis

    def planned_apis(self):
        if not self.apis:
            self.apis = load_selection(self.dir)
        return self.apis

    # ------------------------------------------------------------------
    # 进度（供 monitor / status 命令读取）
    # ------------------------------------------------------------------
    def progress(self, phase, **extra):
        payload = {
            "method": self.method, "label": self.label, "lib": self.lib,
            "phase": phase,
            "apis_planned": len(self.apis or []),
            "updated_at": now_str(),
            "pid": os.getpid(),
            "elapsed_s": round(time.time() - self.started, 1),
        }
        payload.update(self.state.compact())
        payload.update(extra)
        try:
            save_json(self.progress_path, payload)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 磁盘护栏：共享盘被其他租户写满时，等待空间恢复而不是写崩
    # ------------------------------------------------------------------
    def _disk_guard(self, floor_gb=None, max_wait_s=None):
        import shutil as _sh
        floor = int(floor_gb if floor_gb is not None
                    else (self.cfg("disk_floor_gb") or 2))
        max_wait = int(max_wait_s if max_wait_s is not None
                       else (self.cfg("disk_wait_max_s") or 7200))
        t0 = time.time()
        while True:
            try:
                free_gb = _sh.disk_usage(self.dir).free / (1 << 30)
            except OSError:
                return True
            if free_gb >= floor:
                return True
            if time.time() - t0 > max_wait:
                raise SystemExit(
                    f"[disk] 剩余 {free_gb:.1f}GB < {floor}GB，等待 {max_wait}s "
                    f"未恢复，退出（进度已持久化，空间恢复后可续跑）")
            if int(time.time() - t0) % 120 < 2:
                self.log(f"[disk] 剩余 {free_gb:.1f}GB < {floor}GB，等待空间释放...")

    # ------------------------------------------------------------------
    # 子进程
    # ------------------------------------------------------------------
    def run(self, cmd, cwd=None, env=None, log_name=None, timeout=None,
            stall_timeout=None, heartbeat=None, rss_cap_mb=0, as_gb=None,
            label="", mem_floor=True, log_header=True):
        if env is None:
            env = dict(os.environ)
        self._disk_guard()
        if as_gb is None:
            as_gb = self.cfg("child_as_gb")
        floor = self.cfg("mem_floor_mb") if mem_floor else 0
        log_path = None
        if log_name:
            log_path = os.path.join(self.logs, log_name)
        self.log(f"[run] {label or ' '.join(map(str, cmd[:3]))} "
                 f"(timeout={timeout}s rss={rss_cap_mb}MB as={as_gb}GB)")
        res = proc.run(cmd, cwd=cwd, env=env, log_path=log_path,
                       timeout=timeout, stall_timeout=stall_timeout,
                       heartbeat_path=heartbeat,
                       mem_floor_mb=floor,
                       mem_wait_max_s=self.cfg("mem_wait_max_s"),
                       rss_cap_mb=rss_cap_mb, as_gb=as_gb,
                       log_header=log_header, label=label)
        self.log(f"[run] {label or 'child'} -> rc={res.rc} "
                 f"{fmt_secs(res.seconds)} peak={res.rss_peak_mb}MB "
                 f"{res.reason or ''}")
        return res

    # ------------------------------------------------------------------
    # 覆盖率
    # ------------------------------------------------------------------
    def merge_coverage(self):
        cov = merge_coverage(self.cov_parts, self.cov_dir,
                             source=self.env["source"], do_report=True)
        return cov or {}

    def coverage_runner(self, progress_cb=None):
        from r2core.covrunner import CoverageRunner
        return CoverageRunner(self.dir, self.lib, state=self.state,
                              monitor=self.monitor, overrides=self.overrides,
                              log_dir=self.logs, progress_cb=progress_cb)

    def collect_coverage(self, api_dirs, rebuild=False):
        """统一覆盖率回放：程序目录 -> coverage 汇总（API 严/宽覆盖 + 行覆盖）。"""
        import time as _time
        from r2core.covrunner import build_program_map
        prog_map = build_program_map(api_dirs)
        runner = self.coverage_runner()
        runner.prepare(prog_map, rebuild=rebuild)
        last = [0.0]

        def _cb(summary):
            now = _time.time()
            if now - last[0] < 5:
                return
            last[0] = now
            self.progress("coverage",
                          programs_executed=summary.get("executed", 0),
                          programs_total=summary.get("programs", 0),
                          api_strict=summary.get("api_strict", 0))

        runner.progress_cb = _cb
        total_prog = sum(len(p) for p in prog_map.values())
        if self.pbar is not None:
            self.pbar.begin_phase(f"coverage {self.lib}", total_prog, "prog")
            self.pbar.set_sample_fn(runner.done_count)
        self.progress("coverage", programs_total=total_prog,
                      samples_done=runner.done_count())
        summary = runner.collect()
        if self.pbar is not None:
            self.pbar.set_sample_fn(None)
            self.pbar.set_n(summary.get("executed", total_prog))
            # 全量 coverage 报告（torch/TF 需数十秒）单独一个阶段条
            self.pbar.begin_phase(f"coverage report {self.lib}", 1, "step")
        cov = self.merge_coverage()
        if self.pbar is not None:
            self.pbar.set_n(1)
        self.progress("coverage_done",
                      programs_executed=summary.get("executed", 0),
                      samples_done=summary.get("executed", 0),
                      api_strict=summary.get("api_strict", 0),
                      coverage_pct=(cov or {}).get("percent"))
        return summary, cov

    # ------------------------------------------------------------------
    # 结果
    # ------------------------------------------------------------------
    def finish(self, payload):
        payload = dict(payload)
        payload.setdefault("status", "completed")
        payload.update({
            "method": self.method,
            "label": self.label,
            "lib": self.lib,
            "tag": self.tag,
            "dir": self.dir,
            "started": self.started_str,
            "started_ts": self.started,
            "finished": now_str(),
            "seconds": round(time.time() - self.started, 1),
            "apis_planned": len(self.apis or load_selection(self.dir)),
            "env": {"python": self.lib_python(),
                    "coverage_source": self.env["source"]},
            "llm": config.LLM,
        })
        save_json(self.result_path, payload)
        self.state.flush()
        self.log(f"[finish] status={payload['status']} "
                 f"total={fmt_secs(payload['seconds'])} -> {self.result_path}")
        return payload

    def close(self):
        self.state.flush()
        self.monitor.close()
        if self.log_fh:
            try:
                self.log_fh.close()
            except Exception:
                pass


def load_result(leg_dir):
    return load_json(os.path.join(leg_dir, "result.json"))
