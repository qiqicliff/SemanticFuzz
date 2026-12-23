"""SF 实验驱动（编排层）。

复用 SF/src 的算法实现，但把"跑完并留下可续跑数据"作为第一目标：
  * worker 子进程按阶段/逐 API checkpoint；崩溃/僵死由本驱动按心跳强杀重启，
    重启后已完成阶段与记录自动跳过；
  * 覆盖率在变异执行时同步采集（r2core/sf_cov_wrapper.py，框架 import 计入）；
  * 结果从 SF 自身的分类文件 + coverage + token 事件汇总。

用法：
    python r2/r2.py run --method sf --lib pytorch --sample 10 --tag smoke
"""

import json
import os

from r2core import config, resources
from r2core.monitor import _tail_events
from r2core.util import (ensure_dir, fmt_secs, iter_jsonl, list_py_files,
                         load_json, now_str, read_lines, save_json)

from .base import Leg

CATS = ("success", "exception", "runerror", "runcrash", "timeout")


def _api_of_line(line, dir_map=None):
    p = line.split("{")[0].split("|")[0].strip()
    parts = p.split(os.sep)
    for i, seg in enumerate(parts):
        if seg.startswith("mutated_codes_") and i + 1 < len(parts):
            seg = parts[i + 1]
            if dir_map and seg in dir_map:
                return dir_map[seg]
            return seg.split("__c")[0]
    return None


def parse_fuzz_results(leg, dir_map):
    fz = os.path.join(leg.dir, "fuzz_results")
    per_api = {}
    totals = {}
    for cat in CATS:
        p = os.path.join(fz, f"{cat}.txt")
        totals[cat] = 0
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                totals[cat] += 1
                api = _api_of_line(line, dir_map)
                if api:
                    per_api.setdefault(api, {c: 0 for c in CATS})[cat] += 1
    strict = sum(1 for c in per_api.values() if c["success"] > 0)
    loose = sum(1 for c in per_api.values()
                if c["success"] + c["runerror"] + c["exception"] > 0)
    return {
        "totals": totals,
        "api_with_results": len(per_api),
        "api_strict": strict,
        "api_loose": loose,
        "per_api": per_api,
    }


def _sum_tokens(leg):
    tok = {"total": 0, "prompt": 0, "completion": 0, "calls": 0,
           "failed": 0, "by_step": {}}
    path = os.path.join(leg.dir, "events.jsonl")
    _, t, _, _, _ = _tail_events(path, 0)
    tok.update({k: t[k] for k in ("total", "prompt", "completion", "calls",
                                  "failed")})
    tok["by_step"] = t["by_step"]
    return tok


class SFDriver:
    def __init__(self, method, lib, work_root=None, overrides=None, tag=None,
                 limit=None, sample=None, apis_file=None):
        self.leg = Leg(method, lib, work_root=work_root, overrides=overrides,
                       tag=tag)
        self.method = method
        self.mode = config.method_info(method)["mode"]
        self.leg.prepare(limit=limit, sample=sample, apis_file=apis_file)
        self.overrides = overrides or {}
        self.mut_workers, self.llm_workers, self.plan = resources.sf_plan(
            self.overrides)
        self._write_seed()

    def _write_seed(self):
        """SF 的 step1 读取 config.<PREFIX>_SEED；写入本腿的 API 清单。"""
        from r2core.util import write_lines
        import json as _json
        path = os.path.join(self.leg.dir, "seed.jsonl")
        write_lines(path, [_json.dumps({"api_name": a}, ensure_ascii=False)
                           for a in self.leg.planned_apis()])
        return path

    # ------------------------------------------------------------------
    def _worker_cmd(self):
        return [self.leg.lib_python(), "-m", "r2methods.sf_worker",
                "--leg", self.leg.dir, "--lib", self.leg.lib,
                "--mode", self.mode, "--method", self.method]

    def _supervise(self):
        leg = self.leg
        if leg.state.global_done("sf_pipeline"):
            leg.log("[sf] 流水线已完成，跳过执行")
            return True
        attempts = max(1, int(leg.cfg("sf_max_attempts")))
        max_wait = leg.cfg("sf_attempt_timeout_s")
        stall = leg.cfg("sf_stall_timeout_s")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"
        env["R2_OVERRIDES_JSON"] = json.dumps(self.overrides)
        env["R2_WORK_ROOT"] = leg.work_root
        heartbeat = os.path.join(leg.dir, "heartbeat")
        for attempt in range(1, attempts + 1):
            if leg.state.global_done("sf_pipeline"):
                return True
            leg.log(f"[sf] worker 尝试 {attempt}/{attempts} "
                    f"(timeout={fmt_secs(max_wait)}, stall={fmt_secs(stall)})")
            leg.progress("sf_worker", attempt=attempt)
            res = leg.run(self._worker_cmd(), cwd=leg.dir, env=env,
                          log_name=f"sf_worker_{attempt}.log",
                          timeout=max_wait, stall_timeout=stall,
                          heartbeat=heartbeat, rss_cap_mb=0,
                          as_gb=0, label=f"sf_worker#{attempt}")
            if res.rc == 0:
                leg.log("[sf] worker 正常结束")
                leg.state.reload()
                return True
            if res.rc == 3:
                leg.log("[sf] LLM 端点不可用，暂停本腿（可直接重跑续跑）")
                leg.state.reload()
                return False
            leg.log(f"[sf] worker rc={res.rc} ({res.reason})，准备重启续跑")
            leg.state.reload()
        leg.log("[sf] 达到最大尝试次数，仍未完成")
        return False

    # ------------------------------------------------------------------
    def run(self):
        leg = self.leg
        leg.monitor.event("note", msg="sf driver start", method=self.method,
                          mode=self.mode, lib=leg.lib)
        leg.log(f"[sf] {self.plan}")
        # SF 的"进度"以流水线阶段为单位（API 数的真正推进在 mutate 阶段
        # 才会批量落盘；用阶段条 + postfix 里的 samples/token/coverage 更诚实）
        stage_order = {
            "full": ["help", "extract", "decompose", "combos", "partition",
                     "generate", "mutate"],
            "no_boundary": ["help", "extract", "decompose", "combos",
                            "partition", "generate", "mutate"],
            "no_recombine": ["help", "extract", "decompose", "direct_generate", "mutate"],
            "llm_direct": ["help", "extract", "llm_generate", "execute"],
            "random": ["help", "extract", "decompose", "combos",
                        "partition", "generate", "mutate"],
            "combos": ["help", "extract", "decompose", "combos"],
        }.get(self.mode, ["help", "extract", "decompose", "combos",
                          "partition", "generate", "mutate"])
        if leg.pbar is not None:
            leg.pbar.begin_phase("SF pipeline", len(stage_order), "stage")

            def _sf_stage_done():
                prog = load_json(os.path.join(leg.dir, "progress.json"), {}) or {}
                gl = prog.get("globals") or {}
                return sum(1 for st in stage_order if gl.get(st) == "done")
            leg.pbar.set_sample_fn(_sf_stage_done)
        try:
            ok = self._supervise()
        finally:
            if leg.pbar is not None:
                leg.pbar.set_sample_fn(None)
        if leg.pbar is not None:
            leg.pbar.set_n(len(stage_order))
        leg.state.reload()          # 子进程写盘的阶段/计时同步回父进程

        dir_map = {}
        dm_path = os.path.join(leg.dir, "dir_map.json")
        if os.path.exists(dm_path):
            try:
                dir_map = json.load(open(dm_path, encoding="utf-8"))
            except Exception:
                dir_map = {}

        if self.mode == "combos":
            stats = {}
            p = os.path.join(leg.dir, "combos_stats.json")
            if os.path.exists(p):
                stats = json.load(open(p, encoding="utf-8"))
            recs = list(iter_jsonl(os.path.join(leg.dir, "combos.jsonl")))
            return leg.finish({
                "status": "completed" if ok and stats else "partial",
                "mode": self.mode,
                "combos": stats,
                "combos_records": len(recs),
                "tokens": _sum_tokens(leg),
                "timing": self._timing(),
                "coverage_protocol": "combos-only（不生成/不执行代码）",
            })

        if leg.pbar is not None:
            leg.pbar.begin_phase("SF coverage merge", 1, "step")
        cov = leg.merge_coverage()
        if leg.pbar is not None:
            leg.pbar.set_n(1)
        res = parse_fuzz_results(leg, dir_map)
        mut_root = os.path.join(leg.dir, f"mutated_codes_{leg.lib}")
        n_variants = 0
        if os.path.isdir(mut_root):
            for base, _, fns in os.walk(mut_root):
                n_variants += sum(1 for fn in fns
                                  if fn.endswith(".py")
                                  and fn != "__fused__.py")
        # 融合后清理（sweeper）会删除个体变体文件，文件扫描会归零；
        # 真实变体数取 state 计数器（stage_mutate 结束时的统计），取两者较大值。
        try:
            _cnt = int(leg.state.counter("variants") or 0)
            n_variants = max(n_variants, _cnt)
        except Exception:
            pass
        tokens = _sum_tokens(leg)
        timing = self._timing()
        status = "completed" if (ok and leg.state.global_done("sf_pipeline")) \
            else "partial"
        return leg.finish({
            "status": status,
            "mode": self.mode,
            "programs": n_variants,
            "apis_attempted": res["api_with_results"],
            "api_strict": res["api_strict"],
            "api_loose": res["api_loose"],
            "categories": res["totals"],
            "coverage": cov,
            "tokens": tokens,
            "timing": timing,
            "coverage_protocol": "inline（变异执行时同步采集，框架 import 计入）",
            "resource_plan": {"sf": self.plan,
                              "mut_workers": self.mut_workers,
                              "llm_workers": self.llm_workers},
            "notes": [
                "SF 程序在 CPU/GPU 默认模式下执行；coverage 统计目标包行覆盖。",
                "变异执行 = AST 参数边界变异 + 融合 harness（每 API 一次导入）。",
            ],
        })

    def _timing(self):
        leg = self.leg
        stages = {}
        total = 0.0
        for name, rec in (leg.state.data.get("globals") or {}).items():
            sec = float(rec.get("seconds") or 0)
            if sec:
                stages[name] = sec
                total += sec
        return {
            "gen_seconds": round(total, 1),
            "coverage_seconds": 0.0,
            "stages": stages,
        }
