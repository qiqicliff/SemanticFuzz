"""DFuzz 驱动：保留原方法四步流水线（genPrograms → genPrompts → runPrompts
→ extract），LLM 用统一 Qwen3-80b 后端（temperature=0）。

工程化增强（不改方法语义）：
  * 每次实验腿一个独立的工具副本（避免与 exp 目录互相污染）；
  * genPrograms 按 API 分片并行（每片独立 api_programs.json，最后合并）——
    原版单进程串行在 1992/4403 个 API 上要几十小时，分片只并行"互不依赖的
    初始程序生成"，提示词/自调试/执行验证逻辑完全不变；
  * 四个步骤各自超时 + 重启续跑：genPrograms 按 API 续跑、runPrompts 工具
    自身按已完成 prompt 续跑、extract 按 finished.pkl 续跑；
  * LLM 调用量从 gen_program/llm_usage.jsonl 汇总。
"""

import glob
import json
import os
import pickle
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from r2core import config, resources
from r2core.util import (count_lines, ensure_dir, fmt_secs, load_json,
                         run_capture, save_json)

from .base import Leg

CODE_ARGS = ["--exclude", "__pycache__"]


class DFuzzDriver:
    def __init__(self, method, lib, work_root=None, overrides=None, tag=None,
                 limit=None, sample=None, apis_file=None):
        self.leg = Leg(method, lib, work_root=work_root, overrides=overrides,
                       tag=tag)
        self.leg.prepare(limit=limit, sample=sample, apis_file=apis_file)
        self.overrides = overrides or {}
        self.tool = config.TOOLS["dfuzz"]
        self.full = self.tool["full_lib"][lib]
        self.cache = os.path.join(self.leg.work_root, "_tools", "dfuzz")
        self.tool_dir = os.path.join(self.leg.dir, "tool")
        self.gen = os.path.join(self.tool_dir, "gen_program")
        self.shard_n, self.plan = resources.dfuzz_plan(self.overrides)
        self.shard_n = max(1, self.shard_n)
        self.step_timeout = int(self.leg.cfg("dfuzz_step_timeout_s"))
        self.max_attempts = int(self.leg.cfg("dfuzz_max_attempts"))
        self.gen_rss = int(self.leg.cfg("dfuzz_gen_rss_mb"))
        self.python = self.tool["python"]
        self.missing = []
        # genPrograms 的 self_debug 用 PATH 里的 `python` 执行生成代码；
        # 必须指向带 torch/tf 的 DFuzz 环境（原 exp 冒烟脚本同样设置）
        self.env = dict(os.environ)
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env["PATH"] = (os.path.dirname(self.python) + os.pathsep
                            + self.env.get("PATH", ""))
        self.env["DFUZZ_LLM_THREADS"] = str(
            config.get("dfuzz_llm_threads", self.overrides))
        self.env["DFUZZ_LLM_RETRIES"] = str(
            config.get("dfuzz_llm_retries", self.overrides))
        self.env["DFUZZ_LLM_CONCURRENCY"] = str(
            config.get("dfuzz_llm_threads", self.overrides))
        # LLM 网关：所有 DFuzz 的 LLM 流量走本地网关（全局限流/熔断）
        if int(config.get("llm_proxy_enabled", self.overrides) or 0):
            from r2core import llm_proxy
            llm_proxy.ensure_running(self.leg.work_root, self.overrides)
            self.llm_base = f"http://127.0.0.1:{config.get('llm_proxy_port', self.overrides)}/v1"
        else:
            self.llm_base = None

    # ------------------------------------------------------------------
    # 工具副本
    # ------------------------------------------------------------------
    def _build_cache(self):
        """把 exp 的 DFUZZ 工具裁剪成一份干净缓存（只含代码 + 参考数据）。"""
        if os.path.exists(os.path.join(self.cache, "gen_program", "genPrograms.py")):
            return
        src = self.tool["src"]
        ensure_dir(self.cache)
        ensure_dir(os.path.join(self.cache, "gen_program"))
        ensure_dir(os.path.join(self.cache, "get_api_reference", "results", self.full))
        ensure_dir(os.path.join(self.cache, "edge_case_extraction", "results"))
        # 代码
        for fn in os.listdir(os.path.join(src, "gen_program")):
            if fn.endswith(".py"):
                shutil.copy2(os.path.join(src, "gen_program", fn),
                             os.path.join(self.cache, "gen_program", fn))
        rc, out = run_capture(["rsync", "-a", "--exclude", "__pycache__",
                               os.path.join(src, "gen_program", "openai_parallel_toolkit"),
                               os.path.join(self.cache, "gen_program") + "/"],
                              timeout=300)
        if rc != 0:
            raise SystemExit(f"DFuzz 工具缓存复制失败: {out[-500:]}")
        # 参考数据（全量，腿内再过滤）
        for rel in (f"get_api_reference/results/{self.full}/api_description.json",
                    f"get_api_reference/results/{self.full}/apis_info.json",
                    "edge_case_extraction/results/unique_mutators.json",
                    "config.json"):
            s = os.path.join(src, rel)
            d = os.path.join(self.cache, rel)
            ensure_dir(os.path.dirname(d))
            if os.path.exists(s):
                shutil.copy2(s, d)
        self._rewrite_llm_base(os.path.join(self.cache, "config.json"))
        self.leg.log(f"[dfuzz] 工具缓存就绪: {self.cache}")

    def _prepare_tool(self):
        self._build_cache()
        # 缓存也打补丁，后续腿副本直接继承
        self._patch_gen(os.path.join(self.cache, "gen_program"))
        marker = os.path.join(self.tool_dir, "gen_program", "genPrograms.py")
        if not os.path.exists(marker):
            ensure_dir(self.tool_dir)
            rc, out = run_capture(["rsync", "-a", self.cache + "/",
                                   self.tool_dir + "/"], timeout=600)
            if rc != 0:
                raise SystemExit(f"DFuzz 腿工具副本失败: {out[-500:]}")
            self._patch_paths()
        for d in (os.path.join(self.gen, "tmp"),
                  os.path.join(self.gen, "outputs", "torch"),
                  os.path.join(self.gen, "outputs_tensorflow", "tensorflow"),
                  os.path.join(self.gen, "results", self.full)):
            ensure_dir(d)
        self._patch_tool()
        self._filter_refs()

    @staticmethod
    def _patch_gen(gen):
        """鲁棒性补丁（不改方法语义/提示词）：
        1) toolkit 单请求加 request_timeout，避免统一后端偶发挂起；
        2) toolkit 重试循环对所有异常都计数（原版对部分错误 continue 不计数，
           会无限重试 —— exp 期 DFuzz 单步卡 23h 的根因之一）；
        3) runPrompts 线程数/重试数可配置（默认 8/2，原版硬编码 20/5）。
        """
        # 1) model.py: request_timeout
        md = os.path.join(gen, "openai_parallel_toolkit", "api", "model.py")
        if os.path.exists(md):
            txt = open(md, encoding="utf-8").read()
            if "request_timeout" not in txt:
                txt = txt.replace(
                    "temperature = 0,",
                    "temperature = 0,\n"
                    "                max_tokens=2048,\n"
                    "                request_timeout=180,", 1)
                with open(md, "w", encoding="utf-8") as f:
                    f.write(txt)
        # 2) request.py: 所有异常都计数
        rq = os.path.join(gen, "openai_parallel_toolkit", "api", "request.py")
        if os.path.exists(rq):
            txt = open(rq, encoding="utf-8").read()
            if "r2: 统一计数" not in txt:
                txt = txt.replace(
                    "        except Exception as e:\n",
                    "        except Exception as e:\n            "
                    "attempts += 1  # r2: 统一计数，防止无限重试\n", 1)
                # 原来的 attempts += 1 保留也无害，但避免重复计数
                txt = txt.replace(
                    "            attempts += 1\n\n    if not completion:",
                    "\n    if not completion:", 1)
                with open(rq, "w", encoding="utf-8") as f:
                    f.write(txt)
        # 3) keys.py: 统一后端只有 1 个 key，原版 KeyManager 会把并发压成 1
        #    （get_new_key 无可用 key 时 sleep 1~5s 递归），runPrompts 实际串行。
        #    这里在设置 DFUZZ_LLM_CONCURRENCY 时允许 N 个线程共享同一 key。
        kp = os.path.join(gen, "openai_parallel_toolkit", "api", "keys.py")
        if os.path.exists(kp):
            txt = open(kp, encoding="utf-8").read()
            if "DFUZZ_LLM_CONCURRENCY" not in txt:
                txt = txt.replace(
                    "    def get_key_length(self):\n        return len(self.keys)",
                    "    def get_key_length(self):\n"
                    "        import os\n"
                    "        return max(len(self.keys), int(os.environ.get("
                    "'DFUZZ_LLM_CONCURRENCY', '0') or 0))", 1)
                txt = txt.replace(
                    "    def get_new_key(self, key=None) -> str:\n",
                    "    def get_new_key(self, key=None) -> str:\n"
                    "        import os\n"
                    "        if int(os.environ.get('DFUZZ_LLM_CONCURRENCY', "
                    "'0') or 0) > 0:\n"
                    "            return next(iter(self.keys))\n", 1)
                txt = txt.replace(
                    "    def release_key(self, key):\n",
                    "    def release_key(self, key):\n"
                    "        import os\n"
                    "        if int(os.environ.get('DFUZZ_LLM_CONCURRENCY', "
                    "'0') or 0) > 0:\n"
                    "            return\n", 1)
                txt = txt.replace(
                    "    def remove_key(self, key):\n",
                    "    def remove_key(self, key):\n"
                    "        import os\n"
                    "        if int(os.environ.get('DFUZZ_LLM_CONCURRENCY', "
                    "'0') or 0) > 0:\n"
                    "            return\n", 1)
                with open(kp, "w", encoding="utf-8") as f:
                    f.write(txt)

        # 3) runPrompts.py: 线程/重试可配置
        rp = os.path.join(gen, "runPrompts.py")
        if os.path.exists(rp):
            txt = open(rp, encoding="utf-8").read()
            if "DFUZZ_LLM_THREADS" not in txt:
                txt = txt.replace(
                    "  ParallelToolkit(config_path=\"../config.json\",\n"
                    "                   input_path=input_path,\n"
                    "                   output_path=output_path, threads = 20).run()",
                    "  import os as _os\n"
                    "  _threads = int(_os.environ.get('DFUZZ_LLM_THREADS', '20'))\n"
                    "  _retries = int(_os.environ.get('DFUZZ_LLM_RETRIES', '5'))\n"
                    "  ParallelToolkit(config_path=\"../config.json\",\n"
                    "                   input_path=input_path,\n"
                    "                   output_path=output_path, threads=_threads,\n"
                    "                   max_retries=_retries).run()")
                with open(rp, "w", encoding="utf-8") as f:
                    f.write(txt)

    def _patch_tool(self):
        self._rewrite_llm_base(os.path.join(self.tool_dir, "config.json"))
        self._patch_gen(self.gen)

    def _patch_paths(self):
        """把 gen_prompts 里写死的 exp/DFUZZ 绝对路径改成本腿工具目录。"""
        old = "/path/to/work/2026/exp/tools/DFUZZ"
        for fn in ("gen_prompts_for_mutators_torch.py",
                   "gen_prompts_for_mutators_tf.py"):
            p = os.path.join(self.gen, fn)
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                text = f.read()
            text = text.replace(old, self.tool_dir)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)

    def _filter_refs(self):
        """把参考数据过滤到本腿 API 集合（缺失 API 记入 missing）。"""
        apis = self.leg.planned_apis()
        want = set(apis)
        src_desc = os.path.join(self.cache, "get_api_reference", "results",
                                self.full, "api_description.json")
        src_info = os.path.join(self.cache, "get_api_reference", "results",
                                self.full, "apis_info.json")
        full_desc = load_json(src_desc, {}) or {}
        full_info = load_json(src_info, {}) or {}
        desc = {a: full_desc[a] for a in apis if a in full_desc}
        info = {a: full_info[a] for a in apis if a in full_info}
        self.missing = [a for a in apis if a not in full_desc]
        # genPrograms 读 ../get_api_reference/api_description.json
        save_json(os.path.join(self.tool_dir, "get_api_reference",
                               "api_description.json"), desc)
        # genPrompts 读 ../get_api_reference/results/<full>/...
        save_json(os.path.join(self.tool_dir, "get_api_reference", "results",
                               self.full, "api_description.json"), desc)
        save_json(os.path.join(self.tool_dir, "get_api_reference", "results",
                               self.full, "apis_info.json"), info)
        self.leg.log(f"[dfuzz] {self.plan}")
        self.leg.log(f"[dfuzz] 参考数据: description={len(desc)} "
                     f"apis_info={len(info)} missing={len(self.missing)}")
        if self.missing:
            self.leg.log(f"[dfuzz] 参考缺失示例: {self.missing[:5]}")

    def _rewrite_llm_base(self, path):
        """把 openai toolkit 的 api_base 指向本地 LLM 网关。"""
        if not getattr(self, "llm_base", None) or not os.path.exists(path):
            return
        try:
            cfg = json.load(open(path, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        if cfg.get("api_base") != self.llm_base:
            cfg["api_base"] = self.llm_base
            save_json(path, cfg)

    # ------------------------------------------------------------------
    def _step(self, cmd, cwd, log_name, label, timeout=None, rss=0):
        return self.leg.run(cmd, cwd=cwd, env=self.env, log_name=log_name,
                            timeout=timeout or self.step_timeout,
                            rss_cap_mb=rss, as_gb=0, label=label)

    # ------------------------------------------------------------------
    # Step 1: genPrograms（分片并行 + 逐 API 续跑）
    # ------------------------------------------------------------------
    def _shard_dir(self, i, n):
        return os.path.join(self.leg.dir, "run", "shards", f"s{i}")

    def _prepare_shard(self, i, shard_apis):
        sd = self._shard_dir(i, self.shard_n)
        sgen = os.path.join(sd, "gen_program")
        if not os.path.exists(os.path.join(sgen, "genPrograms.py")):
            ensure_dir(sgen)
            for fn in os.listdir(self.gen):
                p = os.path.join(self.gen, fn)
                if fn.endswith(".py") and os.path.isfile(p):
                    shutil.copy2(p, os.path.join(sgen, fn))
            for d in ("openai_parallel_toolkit", "validate.py"):
                s = os.path.join(self.gen, d)
                if os.path.isdir(s):
                    run_capture(["rsync", "-a", "--exclude", "__pycache__",
                                 s + "/", os.path.join(sgen, d) + "/"],
                                timeout=300)
            ensure_dir(os.path.join(sgen, "tmp"))
            shutil.copy2(os.path.join(self.tool_dir, "config.json"),
                         os.path.join(sd, "config.json"))
            self._rewrite_llm_base(os.path.join(sd, "config.json"))
            # 71MB 的 api_description.json 只读一次，不能每个 API 读一遍
            desc_all = (load_json(os.path.join(
                self.tool_dir, "get_api_reference",
                "api_description.json"), {}) or {})
            save_json(os.path.join(sd, "get_api_reference",
                                   "api_description.json"),
                      {a: desc_all.get(a, "") for a in shard_apis})
        return sd, sgen

    def _run_shard(self, i, shard_apis):
        sd, sgen = self._prepare_shard(i, shard_apis)
        target = len(shard_apis)
        res_file = os.path.join(sgen, "api_programs.json")
        best = -1
        no_progress = 0
        for attempt in range(1, self.max_attempts + 1):
            got = len(load_json(res_file, {}) or {})
            if got >= target:
                return {"shard": i, "status": "done", "apis": got,
                        "attempts": attempt - 1}
            res = self._step([self.python, "genPrograms.py"], cwd=sgen,
                             log_name=os.path.join(
                                 "dfuzz", f"gen_shard{i}.log"),
                             label=f"dfuzz/gen#{i}.{attempt}",
                             timeout=self.step_timeout, rss=self.gen_rss)
            got = len(load_json(res_file, {}) or {})
            if got > best:
                best = got
                no_progress = 0
            else:
                no_progress += 1
            self.leg.log(f"[dfuzz] shard{i} attempt={attempt} rc={res.rc} "
                         f"apis={got}/{target}")
            if got >= target:
                return {"shard": i, "status": "done", "apis": got,
                        "attempts": attempt}
            if res.rc == 0 and got > 0:
                return {"shard": i, "status": "done", "apis": got,
                        "attempts": attempt}
            if res.rc == 0 and got == 0:
                self.leg.log(f"[dfuzz] shard{i} rc=0 但 0 个程序，重试")
                time.sleep(2)
            if no_progress >= 3:
                break
            time.sleep(5)
        return {"shard": i, "status": "partial", "apis": best,
                "attempts": self.max_attempts}

    def _gen_programs(self):
        apis = [a for a in self.leg.planned_apis() if a not in set(self.missing)]
        if not apis:
            raise SystemExit("[dfuzz] 没有可生成参考的 API")
        n = min(self.shard_n, len(apis))
        self.shard_n = n
        shards = [apis[i::n] for i in range(n)]

        def _shard_done():
            total = 0
            for i in range(n):
                total += len(load_json(os.path.join(
                    self._shard_dir(i, n), "gen_program",
                    "api_programs.json"), {}) or {})
            return total

        if self.leg.pbar is not None:
            self.leg.pbar.begin_phase("dfuzz genPrograms", len(apis), "api")
            self.leg.pbar.set_sample_fn(_shard_done)
        self.leg.log(f"[dfuzz] genPrograms: {len(apis)} API -> {n} 片")
        self.leg.progress("dfuzz_gen_programs", shards=n,
                          apis_total=len(apis), apis_done=_shard_done())
        stop = threading.Event()

        def _ticker():
            while not stop.wait(5):
                self.leg.progress("dfuzz_gen_programs", shards=n,
                                  apis_total=len(apis),
                                  apis_done=_shard_done())

        th = threading.Thread(target=_ticker, daemon=True)
        th.start()
        results = []
        try:
            with ThreadPoolExecutor(max_workers=n,
                                    thread_name_prefix="dfuzzgen") as ex:
                futs = {ex.submit(self._run_shard, i, sh): i
                        for i, sh in enumerate(shards)}
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    self.leg.log(f"[dfuzz] shard 完成 {r}")
                    self.leg.progress("dfuzz_gen_programs",
                                      shards_done=len(results),
                                      apis_total=len(apis),
                                      apis_done=_shard_done())
        finally:
            stop.set()
            th.join(timeout=5)
        # 合并 api_programs.json
        merged = {}
        for i in range(n):
            part = load_json(os.path.join(self._shard_dir(i, n), "gen_program",
                                          "api_programs.json"), {}) or {}
            merged.update(part)
        save_json(os.path.join(self.gen, "api_programs.json"), merged)
        save_json(os.path.join(self.gen, "results", self.full,
                               "api_programs.json"), merged)
        # TF/PT 脚本硬编码读 results/<torch|tf>/api_programs.json，补一份短名路径
        short = "torch" if self.full.startswith("torch") else "tf"
        ensure_dir(os.path.join(self.gen, "results", short))
        save_json(os.path.join(self.gen, "results", short,
                               "api_programs.json"), merged)
        if self.leg.pbar is not None:
            self.leg.pbar.set_sample_fn(None)
            self.leg.pbar.set_n(len(merged))
        self.leg.log(f"[dfuzz] api_programs 合并: {len(merged)}")
        return {"total": len(apis), "generated": len(merged),
                "partial": sum(1 for r in results
                               if r.get("status") != "done")}

    # ------------------------------------------------------------------
    # Step 2-4
    # ------------------------------------------------------------------
    def _gen_prompts(self):
        entry, out_rel, _prom = self.tool["entries"][self.leg.lib]
        outputs = os.path.join(self.gen, out_rel)
        ensure_dir(outputs)
        if os.path.exists(os.path.join(outputs, "output.jsonl")):
            self.leg.log("[dfuzz] 已有 output.jsonl，跳过 genPrompts")
            return {"skipped": True}
        res = self._step([self.python, entry], cwd=self.gen,
                         log_name=os.path.join("dfuzz", "gen_prompts.log"),
                         label="dfuzz/genPrompts", timeout=3600)
        if res.rc != 0:
            raise RuntimeError(f"genPrompts rc={res.rc}")
        n = count_lines(os.path.join(outputs, "Prompts.jsonl"))
        self.leg.log(f"[dfuzz] Prompts: {n} 条")
        return {"prompts": n}

    def _run_prompts(self):
        _entry, out_rel, prom_name = self.tool["entries"][self.leg.lib]
        outputs = os.path.join(self.gen, out_rel)
        prompts = os.path.join(outputs, prom_name)
        if not os.path.exists(prompts):
            raise RuntimeError(f"Prompts 不存在: {prompts}")
        out = os.path.join(outputs, "output.jsonl")
        target = count_lines(prompts)
        self.leg.progress("dfuzz_run_prompts", prompts_total=target,
                          prompts_done=0)
        if self.leg.pbar is not None:
            self.leg.pbar.begin_phase("dfuzz runPrompts", target, "prompt")
            self.leg.pbar.set_sample_fn(lambda: count_lines(out))
        # 每 5s 把 prompts 进度写进 progress.json（tqdm postfix / 监控可见）
        stop_evt = threading.Event()

        def _tick():
            while not stop_evt.wait(5):
                try:
                    self.leg.progress("dfuzz_run_prompts",
                                      prompts_total=target,
                                      prompts_done=count_lines(out))
                except Exception:
                    pass
        threading.Thread(target=_tick, daemon=True,
                         name="dfuzz-prompt-progress").start()
        best = -1
        no_progress = 0
        self.leg.log(f"[dfuzz] runPrompts: {target} 条, "
                     f"threads={self.leg.cfg('dfuzz_llm_threads')}")
        for attempt in range(1, self.max_attempts + 1):
            got = count_lines(out)
            if got >= target:
                stop_evt.set()
                return {"prompts": target, "answered": got,
                        "attempts": attempt - 1}
            res = self._step([self.python, "runPrompts.py", prompts, out],
                             cwd=self.gen,
                             log_name=os.path.join("dfuzz", "run_prompts.log"),
                             label=f"dfuzz/runPrompts#{attempt}",
                             timeout=min(self.step_timeout, 1800), rss=8000)
            got = count_lines(out)
            self.leg.progress("dfuzz_run_prompts", prompts_total=target,
                              prompts_done=got, attempt=attempt)
            self.leg.log(f"[dfuzz] runPrompts attempt={attempt} rc={res.rc} "
                         f"{got}/{target}")
            if got >= target:
                stop_evt.set()
                if self.leg.pbar is not None:
                    self.leg.pbar.set_sample_fn(None)
                    self.leg.pbar.set_n(got)
                return {"prompts": target, "answered": got,
                        "attempts": attempt}
            if got > best:
                best = got
                no_progress = 0
            else:
                no_progress += 1
            if no_progress >= 3:
                break
            time.sleep(5)
        stop_evt.set()
        if self.leg.pbar is not None:
            self.leg.pbar.set_sample_fn(None)
            self.leg.pbar.set_n(best)
        return {"prompts": target, "answered": best,
                "attempts": self.max_attempts, "partial": True}

    def _extract(self):
        _entry, out_rel, _prom = self.tool["entries"][self.leg.lib]
        outputs = os.path.join(self.gen, out_rel)
        res = self._step([self.python, "extract_programs.py", outputs],
                         cwd=self.gen,
                         log_name=os.path.join("dfuzz", "extract.log"),
                         label="dfuzz/extract", timeout=3600)
        n = 0
        g1 = os.path.join(outputs, "group1")
        if os.path.isdir(g1):
            n = sum(1 for f in os.listdir(g1) if f.endswith(".py"))
        self.leg.log(f"[dfuzz] extract rc={res.rc}, group1={n}")
        return {"group1": n, "rc": res.rc}

    # ------------------------------------------------------------------
    def _normalize(self):
        _entry, out_rel, _prom = self.tool["entries"][self.leg.lib]
        outputs = os.path.join(self.gen, out_rel)
        index_path = os.path.join(outputs, "INDEX.pkl")
        g1 = os.path.join(outputs, "group1")
        api_dirs = {}
        total = 0
        import_line = config.ENVS[self.leg.lib]["import_line"]
        if not os.path.exists(index_path):
            self.leg.log("[dfuzz] INDEX.pkl 缺失，无法归一化程序")
            return api_dirs
        with open(index_path, "rb") as f:
            index = pickle.load(f)
        by_api = {}
        for key, num in index.items():
            api = str(key).rsplit("-", 1)[0]
            by_api.setdefault(api, []).append(num)
        for api, nums in by_api.items():
            dst_dir = os.path.join(self.leg.programs, api)
            ensure_dir(dst_dir)
            n_api = 0
            for num in sorted(set(nums)):
                src = os.path.join(g1, f"{num}.py")
                if not os.path.exists(src):
                    continue
                dst = os.path.join(dst_dir, f"{num}.py")
                if not os.path.exists(dst):
                    code = open(src, encoding="utf-8", errors="replace").read()
                    if ("import torch" not in code
                            and "import tensorflow" not in code):
                        code = import_line + "\n" + code
                    with open(dst, "w", encoding="utf-8") as fh:
                        fh.write(code)
                n_api += 1
                total += 1
            if n_api:
                api_dirs[api] = [dst_dir]
        self.leg.log(f"[dfuzz] 归一化 {total} 个程序 / {len(api_dirs)} API")
        self.programs_generated = total
        return api_dirs

    # ------------------------------------------------------------------
    @staticmethod
    def _tokens(leg):
        tok = {"calls": 0, "prompt": 0, "completion": 0, "total": 0,
               "files": 0}
        # 工具主副本在 <leg>/tool，分片在 <leg>/run/shards；两处都有
        # llm_usage.jsonl（genPrograms 与 runPrompts 工具各自追加）
        for p in glob.glob(os.path.join(leg.dir, "**", "llm_usage.jsonl"),
                           recursive=True):
            tok["files"] += 1
            for line in open(p, encoding="utf-8", errors="replace"):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tok["calls"] += 1
                tok["prompt"] += int(r.get("prompt") or 0)
                tok["completion"] += int(r.get("completion") or 0)
        tok["total"] = tok["prompt"] + tok["completion"]
        return tok

    # ------------------------------------------------------------------
    def run(self):
        leg = self.leg
        leg.monitor.event("note", msg="dfuzz driver start",
                          shards=self.shard_n)
        self._prepare_tool()
        gen_t0 = time.time()
        self.leg.progress("dfuzz_prepare")
        info_gen = self._gen_programs()
        info_prom = self._gen_prompts()
        info_run = self._run_prompts()
        info_ext = self._extract()
        gen_seconds = round(time.time() - gen_t0, 1)
        api_dirs = self._normalize()

        cov_t0 = time.time()
        summary, cov = leg.collect_coverage(api_dirs)
        coverage_seconds = round(time.time() - cov_t0, 1)
        tokens = self._tokens(leg)

        status = ("completed"
                  if not info_gen.get("partial") and not info_run.get("partial")
                  else "partial")
        return leg.finish({
            "status": status,
            "programs": summary.get("programs", 0),
            "programs_generated": getattr(self, "programs_generated", 0),
            "apis_attempted": len(api_dirs),
            "api_strict": summary.get("api_strict", 0),
            "api_loose": summary.get("api_loose", 0),
            "coverage": cov,
            "tokens": tokens,
            "timing": {"gen_seconds": gen_seconds,
                       "coverage_seconds": coverage_seconds,
                       "stages": {"genPrograms": gen_seconds,
                                  "coverage": coverage_seconds}},
            "coverage_protocol": "replay（统一 CPU 回放，coverage.py 行覆盖）",
            "categories": summary.get("totals"),
            "resource_plan": {"dfuzz": self.plan,
                              "shards": self.shard_n,
                              "llm_threads": self.leg.cfg("dfuzz_llm_threads")},
            "dfuzz": {"gen_programs": info_gen, "gen_prompts": info_prom,
                      "run_prompts": info_run, "extract": info_ext,
                      "shards": self.shard_n,
                      "missing_reference": len(self.missing)},
            "notes": [
                "DFuzz 四步流水线 + LLM 后端统一为 qwen3-next-80b"
                "（temperature=0，原 repo GPT-3.5 映射改指该后端）。",
                "genPrograms 按 API 分片并行（仅并行互不依赖的初始程序生成），"
                "其余步骤与提示词保持原实现。",
                "LLM token 从各 gen_program/llm_usage.jsonl 汇总。",
            ],
        })
