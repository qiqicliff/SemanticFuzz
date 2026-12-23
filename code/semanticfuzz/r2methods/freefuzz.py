"""FreeFuzz 驱动：原始配置（MongoDB 挖矿 + 1000 次/API + 3 个 oracle）。

FreeFuzz 只能测其挖矿库收录的 API（PT 562 / TF 1015），因此默认在交集
清单上采样/全量运行，结果里同时记录"方法可测宇宙"。

每 API 一个独立进程（原始 FreeFuzz_api.py），带 RSS 上限（历史上有单 API
吃 80GB 拖垮整机的记录）；逐 API 断点续跑。
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from r2core import config, resources
from r2core.util import (ensure_dir, fmt_secs, list_py_files, read_lines)

from .base import Leg


class FreeFuzzDriver:
    def __init__(self, method, lib, work_root=None, overrides=None, tag=None,
                 limit=None, sample=None, apis_file=None):
        self.leg = Leg(method, lib, work_root=work_root, overrides=overrides,
                       tag=tag)
        self.tool = config.TOOLS["freefuzz"]
        universe_file = self.tool["intersect"].get(lib)
        if not universe_file or not os.path.exists(universe_file):
            raise SystemExit(f"FreeFuzz 的 {lib} 挖矿交集清单缺失: "
                             f"{universe_file}")
        universe = read_lines(universe_file)
        # 数据补全后优先使用 completed 清单（DB 里已有记录的全部 API）；
        # 没有补全文件时退回原挖矿交集。
        comp = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "references", "completed", f"freefuzz_completed_{lib}.txt")
        if os.path.exists(comp):
            universe = read_lines(comp)
            universe_file = comp
        self.universe = set(universe)
        # 统一 API 种子：使用标准数据集同一份选择（PT 1992 / TF 4403）。
        # FreeFuzz 只能测其挖矿库收录的 API；不在库内的 API 记 unsupported，
        # 不启动进程（但 planned 仍为统一数据集规模，保证对比口径一致）。
        self.leg.prepare(limit=limit, sample=sample, apis_file=apis_file,
                         extra_manifest={
                             "method_universe": universe_file,
                             "method_universe_n": len(universe),
                             "requested_limit": limit, "requested_sample": sample,
                         })
        self.overrides = overrides or {}
        self.run_root = ensure_dir(os.path.join(self.leg.dir, "run"))
        self.raw_root = ensure_dir(os.path.join(self.run_root, "raw"))
        self.conf = os.path.join(self.run_root, "freefuzz_exp.conf")
        self._write_conf()
        self.gpus, self.workers, self.plan = resources.freefuzz_plan(
            self.overrides)
        if self.workers <= 0:
            self.workers = 1
        self._rr = 0
        self._lock = threading.Lock()
        self.retries = int(self.leg.cfg("freefuzz_retries"))

    # ------------------------------------------------------------------
    def _write_conf(self):
        """拷贝原始 expr.conf，仅重定向输出目录 +（冒烟时）覆盖执行次数。"""
        with open(self.tool["conf"], encoding="utf-8") as f:
            text = f.read()
        text = text.replace("torch_output = torch-output",
                            f"torch_output = {self.raw_root}")
        text = text.replace("tf_output = tf-output",
                            f"tf_output = {self.raw_root}")
        iters = int(self.leg.cfg("freefuzz_iters"))
        text = text.replace("each_api_run_times = 1000",
                            f"each_api_run_times = {iters}")
        with open(self.conf, "w", encoding="utf-8") as f:
            f.write(text)

    def _next_gpu(self):
        with self._lock:
            g = self.gpus[self._rr % len(self.gpus)]
            self._rr += 1
            return g

    def _success_dir(self, api):
        return os.path.join(self.raw_root, "crash-oracle", "success", api)

    def _has_products(self, api):
        d = self._success_dir(api)
        return os.path.isdir(d) and bool(list_py_files(d))

    # ------------------------------------------------------------------
    def _gen_one(self, api):
        leg = self.leg
        if leg.state.api_done(api, "generate"):
            return api, "skip", 0.0
        if api not in self.universe:
            leg.state.mark_api(api, "generate", "failed",
                               reason="not_in_freefuzz_db")
            leg.monitor.api(api, "generate", "unsupported")
            return api, "unsupported", 0.0
        if self._has_products(api):
            leg.state.mark_api(api, "generate", "done", resumed=True)
            return api, "resume", 0.0
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        gpu = self._next_gpu()
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        libarg = self.tool["lib_arg"][leg.lib]
        timeout = int(leg.cfg("freefuzz_timeout_s"))
        rss = int(leg.cfg("freefuzz_rss_cap_mb"))
        log_name = os.path.join("api", f"freefuzz_{api.replace('.', '_')}.log")
        ensure_dir(os.path.join(leg.logs, "api"))
        last = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            cmd = [self.tool["python"], "FreeFuzz_api.py", self.conf,
                   libarg, api]
            last = leg.run(cmd, cwd=self.tool["src"], env=env,
                           log_name=log_name, timeout=timeout,
                           rss_cap_mb=rss, as_gb=0,
                           label=f"freefuzz/{api}#{attempt + 1}")
            secs = time.time() - t0
            if self._has_products(api):
                leg.state.mark_api(api, "generate", "done",
                                   seconds=round(secs, 1), attempt=attempt + 1)
                leg.monitor.api(api, "generate", "done", secs)
                return api, "done", secs
            # 秒级 rc=0 = 空 API 假完成（exp 期已观察到）
            leg.log(f"[freefuzz] {api} 无产物 rc={last.rc} {secs:.0f}s")
            time.sleep(2)
        leg.state.mark_api(api, "generate", "failed",
                           reason=f"rc={last.rc if last else '?'}")
        leg.monitor.api(api, "generate", "failed")
        return api, "failed", 0.0

    # ------------------------------------------------------------------
    def run(self):
        leg = self.leg
        leg.monitor.event("note", msg="freefuzz driver start",
                          workers=self.workers, iters=leg.cfg("freefuzz_iters"))
        todo = []
        unsupported = 0
        for a in leg.planned_apis():
            if leg.state.api_done(a, "generate"):
                continue
            if a not in self.universe:
                leg.state.mark_api(a, "generate", "failed",
                                   reason="not_in_freefuzz_db")
                unsupported += 1
                continue
            todo.append(a)
        leg.log(f"[freefuzz] {self.plan}")
        leg.log(f"[freefuzz] 待生成 {len(todo)}/{len(leg.apis)} API, "
                f"iters={leg.cfg('freefuzz_iters')}, workers={self.workers}, "
                f"GPUs={self.gpus}")
        already_done = sum(1 for a in leg.planned_apis()
                           if leg.state.api_done(a, "generate"))
        runnable_total = len(leg.planned_apis()) - unsupported
        leg.progress("freefuzz_generate", apis_done=already_done,
                     apis_total=runnable_total,
                     apis_unsupported=unsupported)
        if leg.pbar is not None:
            leg.pbar.begin_phase("freefuzz generate", len(todo), "api")
        t0 = time.time()
        done = already_done
        failed = 0
        if todo:
            with ThreadPoolExecutor(max_workers=self.workers,
                                    thread_name_prefix="ff") as ex:
                futs = {ex.submit(self._gen_one, a): a for a in todo}
                for i, fut in enumerate(as_completed(futs), 1):
                    api, status, secs = fut.result()
                    if status in ("done", "resume"):
                        done += 1
                    elif status == "failed":
                        failed += 1
                    elif status == "unsupported":
                        unsupported += 1
                    if leg.pbar is not None:
                        leg.pbar.update(1)
                    leg.progress("freefuzz_generate", apis_done=done,
                                 apis_total=runnable_total, apis_failed=failed,
                                 current=api, apis_unsupported=unsupported)
                    if i % 5 == 0 or i == len(todo):
                        leg.log(f"[freefuzz] 进度 {i}/{len(todo)} "
                                f"(done={done} failed={failed} "
                                f"unsupported={unsupported})")
        gen_seconds = round(time.time() - t0, 1)

        # --- 归一化：raw/crash-oracle/success/<api>/*.py ---
        api_dirs = {}
        total = 0
        import_line = config.ENVS[leg.lib]["import_line"]
        for api in leg.planned_apis():
            src = self._success_dir(api)
            if not os.path.isdir(src):
                continue
            files = list_py_files(src)
            if not files:
                continue
            dst_dir = os.path.join(leg.programs, api)
            ensure_dir(dst_dir)
            # 合并模式：一个 API 的全部代码片段 → 单个 __merged__.py
            # （每片段独立函数 + BaseException 保护；前期验证不丢覆盖率）
            if int(config.get("freefuzz_merge", self.overrides) or 0):
                blocks = []
                for i, f in enumerate(files):
                    code = open(f, encoding="utf-8", errors="replace").read()
                    if ("import torch" not in code
                            and "import tensorflow" not in code):
                        code = import_line + "\n" + code
                    try:
                        compile(code, f, "exec")
                    except Exception:  # noqa: BLE001
                        continue
                    ind = "\n".join(("    " + ln) if ln.strip() else ""
                                    for ln in code.splitlines())
                    blocks.append(f"def _blk_{i}():\n{ind}\n\n"
                                  f"try:\n    _blk_{i}()\n"
                                  f"except BaseException:\n    pass\n")
                if not blocks:
                    continue
                dst = os.path.join(dst_dir, "__merged__.py")
                with open(dst, "w", encoding="utf-8") as fh:
                    fh.write(import_line + "\n\n# r2 merged harness\n"
                             + "\n".join(blocks))
                total += len(blocks)
                api_dirs[api] = [dst_dir]
                continue
            for i, f in enumerate(files):
                dst = os.path.join(dst_dir, f"{i:04d}_{os.path.basename(f)}")
                if not os.path.exists(dst):
                    code = open(f, encoding="utf-8", errors="replace").read()
                    if ("import torch" not in code
                            and "import tensorflow" not in code):
                        code = import_line + "\n" + code
                    with open(dst, "w", encoding="utf-8") as fh:
                        fh.write(code)
                total += 1
            api_dirs[api] = [dst_dir]
        leg.log(f"[freefuzz] 生成 {fmt_secs(gen_seconds)}，"
                f"归一化 {total} 个 success 程序")

        cov_t0 = time.time()
        summary, cov = leg.collect_coverage(api_dirs)
        coverage_seconds = round(time.time() - cov_t0, 1)

        return leg.finish({
            "status": "completed" if failed == 0 else "partial",
            "programs": total,
            "apis_attempted": len(api_dirs),
            "apis_unsupported": unsupported,
            "api_strict": summary.get("api_strict", 0),
            "api_loose": summary.get("api_loose", 0),
            "coverage": cov,
            "tokens": None,
            "token_note": "FreeFuzz 无 LLM（MongoDB 挖矿 + 变异），token=N/A",
            "timing": {"gen_seconds": gen_seconds,
                       "coverage_seconds": coverage_seconds,
                       "stages": {"generate": gen_seconds,
                                  "coverage": coverage_seconds}},
            "coverage_protocol": "replay（crash-oracle/success 程序，统一 CPU 回放）",
            "categories": summary.get("totals"),
            "resource_plan": {"freefuzz": self.plan,
                              "workers": self.workers, "gpus": self.gpus},
            "notes": [
                "FreeFuzz 原始配置：MongoDB 挖矿 + each_api_run_times="
                f"{leg.cfg('freefuzz_iters')} + crash/cuda/precision 三 oracle。",
                "统一 API 种子为标准数据集（PT 1992 / TF 4403）；"
                "FreeFuzz 只能测其挖矿库收录的 API，库外 API 记 apis_unsupported，"
                "不启动进程（apis_planned 仍为统一数据集规模）。",
                "覆盖率回放使用 crash-oracle/success 下的程序（能正常执行的用例），"
                "与 exp 期协议一致。",
            ],
        })
