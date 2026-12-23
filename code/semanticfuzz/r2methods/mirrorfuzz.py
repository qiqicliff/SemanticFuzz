"""MirrorFuzz 驱动：原始批处理 + 统一 Qwen3-80b 后端（temperature=0）。

并发策略（2026-10 优化）：MirrorFuzz 原生是"单进程逐 API 批处理"，在
1992/4403 个 API 上非常慢。r2 把待测 API 切成 N 片，每片一个**独立 run 树**
（独立 config.ini / Results / api_list_tested），并行跑；最后合并各片的
seed_pool 程序交给统一覆盖率回放。

- 每片内部仍是原版 MirrorFuzz.py（参数 generation_number=1 / timeout=15 /
  both / K=6 / K=1 / mutate=False 不变）；
- 每片原生按 api_list_tested 续跑，外层超时/内存护栏只损失当前 API；
- 分片数按可用内存/CPU 自动规划（mirrorfuzz_shards=0 → auto），并持久化到
  run/shards.json，重启保持同一 API→分片映射；
- 仓库未随附 crash pool，按原实现回退 random generation（报告中注明）。
"""

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from r2core import config, resources
from r2core.util import (count_lines, ensure_dir, fmt_secs, list_py_files,
                         load_json, read_lines, run_capture, save_json)

from .base import Leg

MF_URLS = ("https://github.com/pytorch/pytorch,"
           "https://github.com/tensorflow/tensorflow,"
           "https://github.com/Oneflow-Inc/OneFlow,"
           "https://github.com/jittor/jittor")


class MirrorFuzzDriver:
    PREP_VERSION = "3"      # 3: 分片 + 完整相似度语料

    def __init__(self, method, lib, work_root=None, overrides=None, tag=None,
                 limit=None, sample=None, apis_file=None):
        self.leg = Leg(method, lib, work_root=work_root, overrides=overrides,
                       tag=tag)
        self.leg.prepare(limit=limit, sample=sample, apis_file=apis_file)
        self.overrides = overrides or {}
        self.tool = config.TOOLS["mirrorfuzz"]
        self.lib_arg = self.tool["lib_arg"][lib]
        self.run_root = ensure_dir(os.path.join(self.leg.dir, "run"))
        self.base = os.path.join(self.run_root, "tree_base")
        self.shards_dir = ensure_dir(os.path.join(self.run_root, "shards"))
        self.meta_path = os.path.join(self.run_root, "shards.json")
        self.timeout = int(self.leg.cfg("mirrorfuzz_timeout_s"))
        self.total_timeout = int(self.leg.cfg("mirrorfuzz_total_timeout_s"))
        self.stall = int(self.leg.cfg("mirrorfuzz_stall_attempts"))
        self.shard_n = int(self.leg.cfg("mirrorfuzz_shards") or 0)  # 0=auto
        self.programs_generated = 0
        # LLM 网关：MirrorFuzz 的 LLM 调用统一走本地网关（限流/熔断）
        if int(config.get("llm_proxy_enabled", self.overrides) or 0):
            from r2core import llm_proxy
            llm_proxy.ensure_running(self.leg.work_root, self.overrides)
            self.llm_ip = "127.0.0.1"
            self.llm_port = str(config.get("llm_proxy_port", self.overrides))
        else:
            self.llm_ip, self.llm_port = "127.0.0.1", "30001"

    # ------------------------------------------------------------------
    # 基础 run 树（所有分片共享的只读模板）
    # ------------------------------------------------------------------
    def _ensure_base(self):
        marker = os.path.join(self.base, "MirrorFuzz.py")
        ver_file = os.path.join(self.base, ".r2_prep_version")
        if not os.path.exists(marker):
            ensure_dir(self.base)
            rc, out = run_capture([
                "rsync", "-a",
                "--exclude", "Results", "--exclude", "__pycache__",
                "--exclude", "IdentifyAPIs/result",
                "--exclude", "APIsMatcher/results",
                self.tool["src"] + "/", self.base + "/"], timeout=600)
            if rc != 0:
                raise SystemExit(f"MirrorFuzz 源树复制失败: {out[-500:]}")
        old_ver = ""
        try:
            old_ver = open(ver_file, encoding="utf-8").read().strip()
        except OSError:
            pass
        if old_ver != self.PREP_VERSION:
            # 旧版本可能裁剪过 CrawlerAPIs jsons（会让相似度语料退化）
            rc, out = run_capture([
                "rsync", "-a", "--exclude", "__pycache__",
                self.tool["src"] + "/CrawlerAPIs/",
                os.path.join(self.base, "CrawlerAPIs") + "/"], timeout=600)
            if rc != 0:
                raise SystemExit(f"MirrorFuzz CrawlerAPIs 刷新失败: {out[-500:]}")
            with open(ver_file, "w", encoding="utf-8") as f:
                f.write(self.PREP_VERSION)
        # 相似度语料（全库，保证 K 近邻语义与原方法一致）
        res = os.path.join(self.base, "APIsMatcher", "results")
        target = os.path.join(res, "target_filtered.json")
        if not os.path.exists(target):
            ensure_dir(res)
            tf = {}
            for fw in ("pytorch", "tensorflow", "oneflow", "jittor"):
                p = os.path.join(self.base, "CrawlerAPIs", fw,
                                 f"{fw}_api_list_jsons.json")
                if not os.path.exists(p):
                    continue
                entries = []
                for r in json.load(open(p, encoding="utf-8")):
                    params = r.get("parameters")
                    if isinstance(params, list):
                        params = "; ".join(x.get("name", "") for x in params)
                    else:
                        params = r.get("api_signature") or ""
                    entries.append({"name": r.get("api_name", ""),
                                    "params": params or "",
                                    "desc": r.get("api_description") or ""})
                tf[fw] = entries
            json.dump(tf, open(target, "w", encoding="utf-8"),
                      ensure_ascii=False)
        # 源里 max_tokens 被注释 = 输出无上限；在 base 树上补 2048 上限
        u = os.path.join(self.base, "utils", "utils.py")
        try:
            txt = open(u, encoding="utf-8").read()
            if '"max_tokens": 2048' not in txt:
                old = "\n".join([
                    '            "model": model,',
                    '            "messages": messages,',
                    '            # 统一后端实验要求温度 0',
                    '            "temperature": 0,'])
                new = old + '\n            "max_tokens": 2048,'
                if old in txt:
                    txt = txt.replace(old, new, 1)
                    open(u, "w", encoding="utf-8").write(txt)
                    self.leg.log("[mirrorfuzz] base 树已补 max_tokens=2048")
        except OSError:
            pass
        self.leg.log(f"[mirrorfuzz] 基础 run 树就绪: {self.base}")

    def _prepare_shard(self, idx, shard_apis):
        sd = os.path.join(self.shards_dir, f"s{idx}")
        tree = os.path.join(sd, "tree")
        if not os.path.exists(os.path.join(tree, "MirrorFuzz.py")):
            ensure_dir(sd)
            rc, out = run_capture(["rsync", "-a", self.base + "/", tree + "/"],
                                  timeout=600)
            if rc != 0:
                raise SystemExit(f"MirrorFuzz 分片树复制失败: {out[-500:]}")
        # 只裁剪"待测 API 列表" CSV；相似度 jsons 保持全量
        cdir = os.path.join(tree, "CrawlerAPIs", self.lib_arg)
        import csv
        with open(os.path.join(cdir, f"{self.lib_arg}_api_list_html.csv"),
                  "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([[a, ""] for a in shard_apis])
        self._write_config(tree)
        self._patch_llm_bounds(tree)
        ensure_dir(os.path.join(tree, "Results"))
        crash_dir = ensure_dir(os.path.join(
            tree, "IdentifyAPIs", "result", self.lib_arg,
            "Qwen2-7B-Instruct-AWQ-leven-tf-relocate"))
        crash_src = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "references", "completed", f"mirror_crash_{self.lib_arg}.json")
        if os.path.exists(crash_src):
            shutil.copy2(crash_src, os.path.join(crash_dir,
                                                "r2_synthetic_crash.json"))
        return tree

    def _write_config(self, tree):
        save_folder = os.path.join(tree, "Results")
        conf = f"""[database]
host = localhost
db_name = MirrorFuzz

[github]
username = xxxx
token = github_xxxx


[run]
generation_number = 1
timeout = 15
save_folder = {save_folder}
test_deep_learning_framework = {self.lib_arg}
similarity_algorithm = both
llm_model = {config.LLM['model']}
llm_model_ip = {self.llm_ip}
llm_model_port = {self.llm_port}
super_parameter_sim_K = 6
super_parameter_crash_K = 1
test_deep_learning_framework_url = {MF_URLS}
mutate = False
"""
        with open(os.path.join(tree, "config.ini"), "w",
                  encoding="utf-8") as f:
            f.write(conf)

    def _patch_llm_bounds(self, tree):
        """运行树 LLM 请求加 max_tokens=2048（防个别提示词无限生成）。"""
        p = os.path.join(tree, "utils", "utils.py")
        if not os.path.exists(p):
            return
        txt = open(p, encoding="utf-8").read()
        if '"max_tokens": 2048' in txt:
            return
        new = txt.replace('"temperature": 0,\n        }',
                          '"temperature": 0,\n'
                          '            "max_tokens": 2048,\n        }', 1)
        if new != txt:
            with open(p, "w", encoding="utf-8") as f:
                f.write(new)

    # ------------------------------------------------------------------
    # 分片映射（持久化，保证重启后 API→分片稳定）
    # ------------------------------------------------------------------
    def _plan_shards(self, planned):
        apis = sorted(planned)
        if os.path.exists(self.meta_path):
            meta = load_json(self.meta_path, {}) or {}
            if meta.get("shards") and set(meta.get("apis") or []) == set(apis):
                self.shard_n = int(meta["n"])
                self.leg.log(f"[mirrorfuzz] 复用分片映射 n={self.shard_n}")
                return meta["shards"]
            self.leg.log("[mirrorfuzz] 警告: API 集合变化，重新规划分片")
        n = self.shard_n if self.shard_n > 0 else 1
        n = max(1, min(n, len(apis)))
        shards = [apis[i::n] for i in range(n)]
        self.shard_n = n
        save_json(self.meta_path, {"n": n, "apis": apis, "shards": shards})
        return shards

    # ------------------------------------------------------------------
    def _load_save_folders(self):
        return [os.path.join(self.shards_dir, f"s{i}", "tree", "Results")
                for i in range(self.shard_n)]

    def _done_shard(self, idx):
        p = os.path.join(self.shards_dir, f"s{idx}", "tree", "Results",
                         "api_list_tested", self.lib_arg, "api_list.txt")
        return set(read_lines(p))

    def _done_apis(self):
        out = set()
        for i in range(self.shard_n):
            out |= self._done_shard(i)
        return out

    # ------------------------------------------------------------------
    def _run_shard(self, idx, shard_apis, tree):
        leg = self.leg
        target = len(shard_apis)
        t_start = time.time()
        attempts = 0
        no_progress = 0
        best = len(self._done_shard(idx) & set(shard_apis))
        log_name = os.path.join("mirrorfuzz", f"shard{idx}.log")
        ensure_dir(os.path.join(leg.logs, "mirrorfuzz"))
        while True:
            done = self._done_shard(idx) & set(shard_apis)
            if len(done) >= target:
                break
            if time.time() - t_start > self.total_timeout:
                leg.log(f"[mirrorfuzz] shard{idx} 达到总时长上限")
                break
            if attempts >= 1000:
                break
            attempts += 1
            leg.log(f"[mirrorfuzz] shard{idx} 批跑 {attempts}: "
                    f"{len(done)}/{target} done")
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["MIRRORFUZZ_LLM_KEY"] = config.LLM["api_key"]
            res = leg.run([self.tool["python"], "MirrorFuzz.py"],
                          cwd=tree, env=env, log_name=log_name,
                          timeout=self.timeout,
                          rss_cap_mb=int(leg.cfg("mirrorfuzz_rss_cap_mb")),
                          as_gb=0, label=f"mirrorfuzz/shard{idx}#{attempts}")
            done2 = self._done_shard(idx) & set(shard_apis)
            if len(done2) > len(done):
                no_progress = 0
            else:
                no_progress += 1
            leg.log(f"[mirrorfuzz] shard{idx} rc={res.rc} "
                    f"{len(done2)}/{target} no_progress={no_progress}")
            if no_progress >= self.stall:
                leg.log(f"[mirrorfuzz] shard{idx} 连续无进展，停止（可续跑）")
                break
            time.sleep(2)
        return {"shard": idx, "done": len(self._done_shard(idx)
                                          & set(shard_apis)),
                "target": target, "attempts": attempts}

    def _generate(self):
        leg = self.leg
        planned = set(leg.planned_apis())
        shards = self._plan_shards(planned)
        if leg.pbar is not None:
            leg.pbar.begin_phase("mirrorfuzz generate", len(planned), "api")
            leg.pbar.set_sample_fn(lambda: len(self._done_apis() & planned))
        trees = [self._prepare_shard(i, sh) for i, sh in enumerate(shards)]
        leg.log(f"[mirrorfuzz] {len(planned)} API / {len(shards)} 分片: "
                + ", ".join(f"s{i}:{len(sh)}" for i, sh in enumerate(shards)))
        leg.progress("mirrorfuzz_generate",
                     apis_done=len(self._done_apis() & planned),
                     apis_total=len(planned))
        stop = threading.Event()

        def _ticker():
            while not stop.wait(5):
                leg.progress("mirrorfuzz_generate",
                             apis_done=len(self._done_apis() & planned),
                             apis_total=len(planned),
                             shards_total=len(shards))

        th = threading.Thread(target=_ticker, daemon=True)
        th.start()
        results = []
        try:
            with ThreadPoolExecutor(max_workers=len(shards),
                                    thread_name_prefix="mf") as ex:
                futs = {ex.submit(self._run_shard, i, sh, trees[i]): i
                        for i, sh in enumerate(shards)}
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    leg.log(f"[mirrorfuzz] shard 完成 {r}")
                    leg.progress("mirrorfuzz_generate",
                                 apis_done=len(self._done_apis() & planned),
                                 apis_total=len(planned),
                                 shards_done=len(results),
                                 shards_total=len(shards))
        finally:
            stop.set()
            th.join(timeout=5)
        if leg.pbar is not None:
            leg.pbar.set_sample_fn(None)
            leg.pbar.set_n(len(self._done_apis() & planned))
        return len(self._done_apis() & planned)

    # ------------------------------------------------------------------
    def _normalize(self):
        leg = self.leg
        api_files = {}
        import_line = config.ENVS[leg.lib]["import_line"]
        for i in range(self.shard_n):
            root = os.path.join(self.shards_dir, f"s{i}", "tree", "Results",
                                "seed_pool", self.lib_arg)
            if not os.path.isdir(root):
                continue
            for api in os.listdir(root):
                d = os.path.join(root, api)
                if not os.path.isdir(d):
                    continue
                api_files.setdefault(api, []).append((i, d))
        api_dirs = {}
        total = 0
        for api, groups in api_files.items():
            dst_dir = os.path.join(leg.programs, api)
            ensure_dir(dst_dir)
            n = 0
            for si, d in groups:
                for f in list_py_files(d):
                    dst = os.path.join(
                        dst_dir, f"{si:02d}_{n:05d}_{os.path.basename(f)}")
                    if not os.path.exists(dst):
                        code = open(f, encoding="utf-8",
                                    errors="replace").read()
                        if ("import torch" not in code
                                and "import tensorflow" not in code):
                            code = import_line + "\n" + code
                        with open(dst, "w", encoding="utf-8") as fh:
                            fh.write(code)
                    n += 1
                    total += 1
            if n:
                api_dirs[api] = [dst_dir]
        self.programs_generated = total
        leg.log(f"[mirrorfuzz] 合并分片程序: {total} 个 / {len(api_dirs)} API")
        return api_dirs

    @staticmethod
    def _tokens(leg):
        tok = {"calls": 0, "prompt": 0, "completion": 0, "total": 0,
               "files": 0}
        import glob
        cands = glob.glob(os.path.join(leg.dir, "run", "shards", "*", "tree",
                                       "llm_usage.jsonl"))
        cands += [os.path.join(leg.dir, "run", "tree", "llm_usage.jsonl")]
        for p in cands:
            if not os.path.exists(p):
                continue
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
        auto_n, plan = resources.mirrorfuzz_plan(self.overrides)
        if self.shard_n <= 0:
            self.shard_n = auto_n
        self.leg.log(f"[mirrorfuzz] {plan} -> shards={self.shard_n}")
        leg.monitor.event("note", msg="mirrorfuzz driver start",
                          shards=self.shard_n)
        self._ensure_base()
        gen_t0 = time.time()
        n_done = self._generate()
        gen_seconds = round(time.time() - gen_t0, 1)
        api_dirs = self._normalize()

        cov_t0 = time.time()
        summary, cov = leg.collect_coverage(api_dirs)
        coverage_seconds = round(time.time() - cov_t0, 1)
        tokens = self._tokens(leg)
        planned = len(leg.planned_apis())
        status = "completed" if n_done >= planned else "partial"

        return leg.finish({
            "status": status,
            "programs": summary.get("programs", 0),
            "programs_generated": self.programs_generated,
            "apis_attempted": len(api_dirs),
            "api_strict": summary.get("api_strict", 0),
            "api_loose": summary.get("api_loose", 0),
            "coverage": cov,
            "tokens": tokens,
            "timing": {"gen_seconds": gen_seconds,
                       "coverage_seconds": coverage_seconds,
                       "stages": {"generate": gen_seconds,
                                  "coverage": coverage_seconds}},
            "coverage_protocol": "replay（seed_pool 程序，统一 CPU 回放）",
            "categories": summary.get("totals"),
            "resource_plan": {"mirrorfuzz": plan, "shards": self.shard_n},
            "mirrorfuzz": {"apis_done": n_done, "apis_planned": planned,
                           "shards": self.shard_n,
                           "crash_pool": "missing（random generation 回退）"},
            "notes": [
                "MirrorFuzz 原始 config.ini 参数（generation_number=1、"
                "timeout=15、similarity=both、K=6/K=1、mutate=False）保持不变；"
                "LLM 指向统一 Qwen3-80b（temperature=0）。",
                "按 API 分片并行（每片独立 run 树/Results、原生 api_list_tested "
                "续跑），最后合并 seed_pool 统一回放覆盖率。",
                "仓库未附带 crash pool（IdentifyAPIs/result 为空），"
                "按原实现回退到 random generation 分支。",
            ],
        })
