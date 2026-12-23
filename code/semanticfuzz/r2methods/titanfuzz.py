"""TitanFuzz 驱动：严格对齐原始实验脚本（scripts/run.sh）配置。

原始配置（2026-10 核对 /path/to/work/2024/TitanFuzz/scripts/run.sh）：
    --timeout 60          # 每 API 60s 生成预算（不是 200 个 valid 的上限）
    --max_valid -1        # 不设 valid 上限，跑满 60s
    --batch_size 30
    --seed_pool_size 10
    --seedfolder codex_seed_programs/codex_<lib>_seeds/fix
    --only_valid --relaxargmut
    --seed_selection_algo fitness --mutator_selection_algo ts
    --random_seed 420
    CUDA_VISIBLE_DEVICES=<one gpu>

并发：每个 API 一个独立进程（本地 incoder-1B，约 8.5GB 显存 / 10GB 内存）。
r2 按**当前空闲显存/内存**自动规划 worker 数与 GPU 槽位（titanfuzz_gpus=auto），
不再写死 2 个；可用 --set titanfuzz_gpus=0,3 / titanfuzz_workers=N 覆盖。
"""

import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from r2core import config, resources
from r2core.util import ensure_dir, fmt_secs, list_py_files

from .base import Leg


class TitanFuzzDriver:
    def __init__(self, method, lib, work_root=None, overrides=None, tag=None,
                 limit=None, sample=None, apis_file=None):
        self.leg = Leg(method, lib, work_root=work_root, overrides=overrides,
                       tag=tag)
        self.overrides = overrides or {}
        self.tool = config.TOOLS["titanfuzz"]
        # 统一 API 种子：所有方法都使用标准数据集（PT 1992 / TF 4403 / OF 907）
        # 的同一份选择（limit/sample 也基于它），保证对比口径一致。
        self.leg.prepare(limit=limit, sample=sample, apis_file=apis_file)
        self.run_root = ensure_dir(os.path.join(self.leg.dir, "run", "titan"))
        self.seed_root = ensure_dir(os.path.join(self.leg.dir, "run", "seeds"))
        self.seed_counts = self._prepare_seeds()
        self.fp16 = bool(int(self.leg.cfg("titanfuzz_fp16") or 0))
        self.fp16_runner = None
        if self.fp16:
            self.fp16_runner = ensure_dir(
                os.path.join(self.leg.dir, "run", "fp16_runner"))
            self._write_fp16_runner()
        wait_s = int(self.leg.cfg("titanfuzz_gpu_wait_s") or 0)
        t_wait = time.time()
        while True:
            self.gpus, self.workers, self.plan = resources.titanfuzz_plan(
                self.overrides)
            if self.workers > 0 and self.gpus:
                break
            if time.time() - t_wait > wait_s:
                break
            self.leg.log(f"[titanfuzz] 暂无满足条件的空闲 GPU，等待 60s 再试 "
                         f"({int(time.time() - t_wait)}/{wait_s}s)")
            time.sleep(60)
        if self.workers <= 0 or not self.gpus:
            raise SystemExit(
                "[titanfuzz] 当前没有满足条件的空闲 GPU（每 worker 需约 "
                f"{config.get('titanfuzz_gpu_mem_mb', self.overrides)}MB）。\n"
                f"  {self.plan}\n"
                "  可等待显存释放，或显式指定 --set titanfuzz_gpus=0,3；"
                "若接受降 batch/显存，可 --set titanfuzz_gpu_mem_mb=6000 "
                "--set titanfuzz_batch_size=8 后再试。")
        self._gpu_lock = threading.Lock()
        self._gpu_rr = 0
        self.retries = int(self.leg.cfg("titanfuzz_retries"))

    def _write_fp16_runner(self):
        """可选 fp16：把 sitecustomize 模板复制到 run/fp16_runner，令
        SpanLM 的 AutoModelForCausalLM 以 float16 加载。非原论文配置。"""
        tpl = os.path.join(os.path.dirname(config.__file__),
                           "titan_fp16_sitecustomize.py")
        shutil.copyfile(tpl, os.path.join(self.fp16_runner,
                                          "sitecustomize.py"))

    def _prepare_seeds(self):
        """为统一数据集里每个 API 准备 TitanFuzz 种子目录。

        fix 优先（原 run.sh 配置），缺失时回退 raw（同属原方法种子）；
        两者都没有的 API 无法用 TitanFuzz 生成，记 no_seed。
        用 symlink 指向原种子，避免复制；续跑时幂等。
        """
        lib = self.leg.lib
        home = self.tool["home"]
        roots = [("fix", os.path.join(home, self.tool["seed_dirs"][lib])),
                 ("raw", os.path.join(home,
                                      self.tool["seed_dirs_fallback"][lib])),
                 ("llm", os.path.join(
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "references", "completed", "titanfuzz_seeds", lib))]
        counts = {"fix": 0, "raw": 0, "llm": 0, "missing": 0,
                  "existing": 0}
        for api in self.leg.planned_apis():
            dst = os.path.join(self.seed_root, api)
            if os.path.exists(dst):
                counts["existing"] += 1
                continue
            for kind, root in roots:
                src = os.path.join(root, api)
                if os.path.isdir(src):
                    try:
                        os.symlink(src, dst)
                    except OSError:
                        pass
                    counts[kind] += 1
                    break
            else:
                counts["missing"] += 1
        self.leg.log(f"[titanfuzz] 种子目录: fix={counts['fix']} "
                     f"raw={counts['raw']} llm={counts['llm']} "
                     f"existing={counts['existing']} "
                     f"missing={counts['missing']} "
                     f"（统一数据集 {len(self.leg.planned_apis())} API）")
        return counts

    # ------------------------------------------------------------------
    def _next_gpu(self):
        with self._gpu_lock:
            g = self.gpus[self._gpu_rr % len(self.gpus)]
            self._gpu_rr += 1
            return str(g)

    def _has_products(self, api):
        d = os.path.join(self.run_root, api)
        if not os.path.isdir(d):
            return False
        return bool(list_py_files(d))

    def _cmd(self, api, out_dir):
        leg = self.leg
        libarg = self.tool["lib_arg"][leg.lib]
        cmd = [
            self.tool["python"], "ev_generation.py",
            "--library", libarg, "--api", api,
            "--model_name", self.tool["model"],
            "--seedfolder", self.seed_root,
            "--folder", out_dir,
            # ---- 原始实验脚本参数（scripts/run.sh） ----
            "--max_valid", str(int(leg.cfg("titanfuzz_max_valid"))),
            "--timeout", str(int(leg.cfg("titanfuzz_budget_s"))),
            "--batch_size", str(int(leg.cfg("titanfuzz_batch_size"))),
            "--seed_pool_size", str(int(leg.cfg("titanfuzz_seed_pool"))),
            "--random_seed", "420",
            "--seed_selection_algo", str(leg.cfg("titanfuzz_seed_algo")),
            "--mutator_selection_algo", str(leg.cfg("titanfuzz_mutator_algo")),
        ]
        if int(leg.cfg("titanfuzz_only_valid")):
            cmd.append("--only_valid")
        if int(leg.cfg("titanfuzz_relaxargmut")):
            cmd.append("--relaxargmut")
        return cmd

    def _gen_one(self, api):
        leg = self.leg
        if leg.state.api_done(api, "generate"):
            return api, "skip", 0.0
        if self._has_products(api):
            leg.state.mark_api(api, "generate", "done", resumed=True)
            return api, "resume", 0.0
        if not os.path.isdir(os.path.join(self.seed_root, api)):
            # 原始 run.sh 的 API 清单来自有种子目录的 API；数据集里没有 fix
            # 种子的 API 无法用 TitanFuzz 生成，直接记失败，避免空跑。
            leg.state.mark_api(api, "generate", "failed", reason="no_seed")
            leg.monitor.api(api, "generate", "failed")
            return api, "no_seed", 0.0
        out_dir = os.path.join(self.run_root, api)
        ensure_dir(out_dir)
        timeout = int(leg.cfg("titanfuzz_process_timeout_s")
                      or leg.cfg("titanfuzz_timeout_s"))
        rss = int(leg.cfg("titanfuzz_rss_cap_mb"))
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = self._next_gpu()
        if self.fp16 and self.fp16_runner:
            env["TITANFUZZ_FP16"] = "1"
            old_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = self.fp16_runner + (
                (":" + old_pp) if old_pp else "")
        log_name = os.path.join("api", f"titan_{api.replace('.', '_')}.log")
        ensure_dir(os.path.join(leg.logs, "api"))
        last = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            cmd = self._cmd(api, out_dir)
            last = leg.run(cmd, cwd=self.tool["home"], env=env,
                           log_name=log_name, timeout=timeout,
                           rss_cap_mb=rss, as_gb=0,
                           label=f"titanfuzz/{api}#{attempt + 1}")
            if self._has_products(api):
                leg.state.mark_api(api, "generate", "done",
                                   seconds=round(time.time() - t0, 1),
                                   attempt=attempt + 1)
                leg.monitor.api(api, "generate", "done",
                                time.time() - t0)
                return api, "done", time.time() - t0
            leg.log(f"[titanfuzz] {api} 无产物 rc={last.rc} "
                    f"attempt={attempt + 1}")
            time.sleep(2)
        leg.state.mark_api(api, "generate", "failed",
                           reason=f"rc={last.rc if last else '?'}")
        leg.monitor.api(api, "generate", "failed")
        return api, "failed", 0.0

    # ------------------------------------------------------------------
    def run(self):
        leg = self.leg
        leg.monitor.event("note", msg="titanfuzz driver start",
                          gpus=self.gpus, workers=self.workers)
        todo = []
        no_seed = 0
        for a in leg.planned_apis():
            if leg.state.api_done(a, "generate"):
                continue
            if not os.path.isdir(os.path.join(self.seed_root, a)):
                # 提前处理无种子 API，避免它们占满线程池/让进度条长时间停在 0
                leg.state.mark_api(a, "generate", "failed", reason="no_seed")
                no_seed += 1
                continue
            todo.append(a)
        already_done = sum(1 for a in leg.planned_apis()
                           if leg.state.api_done(a, "generate"))
        runnable_total = len(leg.planned_apis()) - no_seed
        leg.log(f"[titanfuzz] 无 fix/raw 种子跳过 {no_seed} 个 API")
        leg.log(f"[titanfuzz] {self.plan}")
        leg.log(f"[titanfuzz] 待生成 {len(todo)}/{len(leg.apis)} 个 API；"
                f"每 API {leg.cfg('titanfuzz_budget_s')}s 预算、"
                f"batch={leg.cfg('titanfuzz_batch_size')}、"
                f"max_valid={leg.cfg('titanfuzz_max_valid')}（原版 run.sh）")
        leg.progress("titanfuzz_generate", apis_done=already_done,
                     apis_total=runnable_total,
                     apis_failed=0, apis_no_seed=no_seed)
        if leg.pbar is not None:
            leg.pbar.begin_phase("titanfuzz generate", len(todo), "api")
        t0 = time.time()
        done = already_done
        failed = resumed = 0
        if todo:
            with ThreadPoolExecutor(max_workers=self.workers,
                                    thread_name_prefix="titan") as ex:
                futs = {ex.submit(self._gen_one, a): a for a in todo}
                for i, fut in enumerate(as_completed(futs), 1):
                    api, status, secs = fut.result()
                    if status in ("done", "resume"):
                        done += 1
                        if status == "resume":
                            resumed += 1
                    elif status == "failed":
                        failed += 1
                    elif status == "no_seed":
                        no_seed += 1
                    if leg.pbar is not None:
                        leg.pbar.update(1)
                    leg.progress("titanfuzz_generate", apis_done=done,
                                 apis_total=runnable_total, apis_failed=failed,
                                 apis_no_seed=no_seed, current=api)
                    if i % 5 == 0 or i == len(todo):
                        leg.log(f"[titanfuzz] 进度 {i}/{len(todo)} "
                                f"(done={done} failed={failed} "
                                f"no_seed={no_seed})")
        gen_seconds = round(time.time() - t0, 1)

        # --- 归一化程序目录 -> programs/<api> ---
        api_dirs = {}
        total = 0
        for api in leg.planned_apis():
            src = os.path.join(self.run_root, api)
            if not os.path.isdir(src):
                continue
            valid = os.path.join(src, "valid")
            files = list_py_files(valid) if os.path.isdir(valid) \
                else list_py_files(src)
            if not files:
                continue
            dst_dir = os.path.join(leg.programs, api)
            ensure_dir(dst_dir)
            for i, f in enumerate(files):
                dst = os.path.join(dst_dir, f"{i:04d}_{os.path.basename(f)}")
                if not os.path.exists(dst):
                    code = open(f, encoding="utf-8", errors="replace").read()
                    if ("import torch" not in code
                            and "import tensorflow" not in code):
                        code = self._import_line() + "\n" + code
                    with open(dst, "w", encoding="utf-8") as fh:
                        fh.write(code)
                total += 1
            api_dirs[api] = [dst_dir]
        leg.log(f"[titanfuzz] 生成阶段 {fmt_secs(gen_seconds)}，"
                f"归一化 {total} 个程序")

        cov_t0 = time.time()
        summary, cov = leg.collect_coverage(api_dirs)
        coverage_seconds = round(time.time() - cov_t0, 1)

        return leg.finish({
            "status": "completed" if failed == 0 else "partial",
            "programs": total,
            "apis_attempted": len(api_dirs),
            "api_strict": summary.get("api_strict", 0),
            "api_loose": summary.get("api_loose", 0),
            "coverage": cov,
            "tokens": None,
            "token_note": "local facebook/incoder-1B（原始配置，无 API token）",
            "timing": {"gen_seconds": gen_seconds,
                       "coverage_seconds": coverage_seconds,
                       "stages": {"generate": gen_seconds,
                                  "coverage": coverage_seconds}},
            "coverage_protocol": "replay（统一 CPU 回放，coverage.py 行覆盖）",
            "categories": summary.get("totals"),
            "apis_no_seed": no_seed,
            "seed_counts": self.seed_counts,
            "resource_plan": {"titanfuzz": self.plan,
                              "workers": self.workers, "gpus": self.gpus,
                              "fp16": self.fp16},
            "notes": [
                "TitanFuzz 严格使用原始 scripts/run.sh 配置：每 API 60s 预算、"
                "max_valid=-1、batch=30、seed_pool=10、fix 种子、only_valid/"
                "relaxargmut、fitness/ts。",
                "TitanFuzz 使用自带本地 incoder-1B（原始 LLM 配置），"
                "不走统一 Qwen 后端，因此 token 记为 N/A。",
                "worker 数/GPU 槽位按当前空闲显存与内存自动规划；"
                "超时/显存不足按 API 记失败，可续跑。",
                ("可选 fp16 模式已开启（titanfuzz_fp16=1）：显存约减半、"
                 "并发可提高，但生成精度/结果与原 fp32 配置不完全一致。"
                 if self.fp16 else
                 "fp32 原配置；若显存不足可用 --set titanfuzz_fp16=1 "
                 "换取更高并发（非原配置）。"),
                "统一使用标准数据集 API 清单（PT 1992 / TF 4403）；"
                "fix 种子缺失时回退 raw，两者都缺失的 API 计入 apis_no_seed。",
            ],
        })

    def _import_line(self):
        return config.ENVS[self.leg.lib]["import_line"]
