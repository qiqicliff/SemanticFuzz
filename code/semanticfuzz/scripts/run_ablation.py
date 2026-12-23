#!/usr/bin/env python
"""RQ4 消融实验编排（SemanticFuzz）：

  SF (full)        : 分解重组种子 + 语义变异（对照）
  SF-Random        : 分解重组种子 + 随机取值变异（消融"语义变异策略"）
  SF-Direct(no_recombine) : 直接提示种子 + 语义变异（消融"分解重组"）

资源控制：
  * 每库固定 --sample N（默认 100）API，同库三变体用同一份显式 API 清单；
  * 降并发（mut 4 / llm 8 / mirror·func2 各 4）+ 内存/磁盘护栏；
  * PT/TF 的 SF 与 SF-Random 两腿"预置种子"（从冻结的 full/sf 腿拷 100 个
    API 的种子 + 阶段 jsonl，并把 6 个生成阶段预标记 done），使两腿用
    逐字节相同的种子、只差变异策略，且省掉最贵的 LLM 种子生成；
  * 三库并行（各自独立 venv），每库内三变体串行。

用法：
  <ORCH_PY> run_ablation.py --dry-run            # 只准备 API 清单/预置种子
  <ORCH_PY> run_ablation.py --n 5 --libs pytorch --methods sf-random  # 冒烟
  <ORCH_PY> run_ablation.py                      # 全量（后台 nohup）
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

R2 = "/path/to/work/2026/SF/sf3/r2"
FULL = os.path.join(R2, "work", "full", "sf")
ABL = os.path.join(R2, "work", "abl")
ORCH_PY = "/path/to/.conda/envs/FreeFuzz/bin/python"
R2PY = os.path.join(R2, "r2.py")

sys.path.insert(0, R2)

ALL_LIBS = ["pytorch", "tensorflow", "oneflow"]
ALL_METHODS = ["sf", "sf-random", "sf-no_recombine"]
# 冻结 full 腿（可预置种子）只覆盖 PT/TF
REUSE_LIBS = ("pytorch", "tensorflow")
# 预置种子仅用于"分解重组种子"变体（SF 与 SF-Random 共用同一份）
REUSE_METHODS = ("sf", "sf-random")
STAGE_JSONL = ["help", "extract", "decompose", "combos", "partition"]
PRE_STAGES = ["help", "extract", "decompose", "combos", "partition",
              "generate"]

# 资源控制（低并发 + 护栏）
SETS = [
    "sf_mut_workers=8",
    "sf_llm_workers=8",
    "sf_mut_seed_workers=8",
    "sf_mirror_workers=4",
    "sf_func2_workers=4",
    "sf_batch_dirs=8",
    "sf_param_cap=16",
    "sf_func_max=8",
    "mem_floor_mb=24000",
    "child_as_gb=24",
]


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sampled_apis(lib, n):
    from r2core.dataset import Dataset
    return Dataset(lib).select(sample=n)


def write_apis_file(lib, apis):
    d = os.path.join(ABL, "apis")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"apis_{lib}.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(apis) + "\n")
    return p


def prepopulate(src_leg, dst_leg, lib, method, apis):
    """从冻结 full 腿拷 100 个 API 的种子 + 阶段 jsonl，并预标记 6 个生成
    阶段 done（使 worker 直接进入 mutate 阶段）。"""
    apis_set = set(apis)
    seeds_src = os.path.join(src_leg, "seeds")
    seeds_dst = os.path.join(dst_leg, "seeds")
    os.makedirs(seeds_dst, exist_ok=True)
    n_copied = 0
    for api in apis:
        s = os.path.join(seeds_src, api)
        d = os.path.join(seeds_dst, api)
        if not os.path.isdir(s):
            continue
        if os.path.isdir(d):
            shutil.rmtree(d)
        shutil.copytree(s, d)
        n_copied += 1
    for st in STAGE_JSONL:
        sp = os.path.join(src_leg, f"{st}.jsonl")
        dp = os.path.join(dst_leg, f"{st}.jsonl")
        if not os.path.exists(sp):
            continue
        with open(sp, encoding="utf-8") as fin, \
                open(dp, "w", encoding="utf-8") as fout:
            for line in fin:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("api_name") in apis_set:
                    fout.write(line)
    for extra in ("combos_stats.json",):
        ep = os.path.join(src_leg, extra)
        if os.path.exists(ep):
            shutil.copy(ep, os.path.join(dst_leg, extra))
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    state = {
        "method": method, "lib": lib,
        "created": now, "updated": now,
        "globals": {st: {"status": "done", "t": now,
                         "note": "prepopulated from full/sf"}
                    for st in PRE_STAGES},
        "apis": {}, "counters": {},
    }
    with open(os.path.join(dst_leg, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    return n_copied


def leg_result_path(method, lib):
    return os.path.join(ABL, method, lib, "result.json")


def run_leg(method, lib, apis_file, logpath):
    cmd = [ORCH_PY, R2PY, "run", "--method", method, "--lib", lib,
           "--tag", "abl", "--apis-file", apis_file]
    for s in SETS:
        cmd += ["--set", s]
    log(f"[start] {method}/{lib}  -> {cmd}")
    with open(logpath, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                 f"{method}/{lib} =====\n")
        try:
            r = subprocess.run(cmd, cwd=R2, stdout=lf,
                                stderr=subprocess.STDOUT)
            log(f"[done] {method}/{lib} rc={r.returncode}")
        except Exception as e:
            log(f"[error] {method}/{lib}: {type(e).__name__}: {e}")
            lf.write(f"\n[orchestrator error] {type(e).__name__}: {e}\n")


def _src_state_generate_done(src_leg):
    """源腿的 generate 阶段是否已标记 done（决定可否安全预置种子）。"""
    try:
        st = json.load(open(os.path.join(src_leg, "state.json")))
        rec = (st.get("globals") or {}).get("generate") or {}
        return rec.get("status") == "done"
    except Exception:
        return False


def _seed_source_for(method, lib):
    """该腿的预置种子来源（无则 None=全新跑）。
    PT/TF：冻结 full/sf 腿；OneFlow 的 sf-random：本批次 abl/sf/oneflow
    （其 generate 完成后，保证 SF 与 SF-Random 用同一份种子）。"""
    if method != "sf-random":
        return None  # SF 腿永远全新生成（它是种子源）；SF-Direct 也全新
    # 种子源 = 本批新 SF 腿（新种子提示词），三库统一；SF 腿 generate
    # 完成后才可预置（保证 SF 与 SF-Random 逐字节同种子）
    src = os.path.join(ABL, "sf", lib)
    if os.path.realpath(src) == os.path.realpath(os.path.join(ABL, method, lib)):
        return None
    if os.path.isdir(os.path.join(src, "seeds")) \
            and _src_state_generate_done(src):
        return src
    return None


def lane(lib, n, methods, log_dir):
    apis = sampled_apis(lib, n)
    apis_file = write_apis_file(lib, apis)
    log(f"[{lib}] 选定 {len(apis)} 个 API -> {apis_file}")
    for method in methods:
        leg_dir = os.path.join(ABL, method, lib)
        os.makedirs(leg_dir, exist_ok=True)
        # 已完成则跳过（幂等）
        if os.path.exists(leg_result_path(method, lib)):
            log(f"[{lib}] {method} 已有 result.json，跳过")
            continue
        src = _seed_source_for(method, lib)
        if src:
            k = prepopulate(src, leg_dir, lib, method, apis)
            log(f"[{lib}] {method} 预置 {k}/{len(apis)} 个 API 种子 "
                f"(源: {src})")
        else:
            log(f"[{lib}] {method} 全新运行（无可用种子源）")
        logpath = os.path.join(log_dir, f"{method}_{lib}.log")
        run_leg(method, lib, apis_file, logpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="每库抽样 API 数")
    ap.add_argument("--libs", default=",".join(ALL_LIBS))
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--dry-run", action="store_true",
                    help="只写 API 清单 + 预置种子，不启动 r2")
    ap.add_argument("--parallel", type=int, default=3,
                    help="并行库数（默认 3）")
    a = ap.parse_args()
    libs = [x for x in a.libs.split(",") if x]
    methods = [x for x in a.methods.split(",") if x]
    log_dir = os.path.join(ABL, "logs")
    os.makedirs(log_dir, exist_ok=True)

    if a.dry_run:
        for lib in libs:
            apis = sampled_apis(lib, a.n)
            p = write_apis_file(lib, apis)
            log(f"[dry] {lib}: {len(apis)} APIs -> {p}")
            for method in methods:
                leg_dir = os.path.join(ABL, method, lib)
                os.makedirs(leg_dir, exist_ok=True)
                src = _seed_source_for(method, lib)
                if src:
                    k = prepopulate(src, leg_dir, lib, method, apis)
                    log(f"[dry] {lib}/{method}: 预置 {k} 种子 (源 {src})")
        log("[dry-run] 完成（未启动 r2）")
        return

    # 全量：并行库，每库内串行变体
    threads = []
    per = max(1, min(a.parallel, len(libs)))
    for i in range(0, len(libs), per):
        chunk = libs[i:i + per]
        for lib in chunk:
            t = threading.Thread(target=lane, args=(lib, a.n, methods,
                                                     log_dir))
            t.start()
            threads.append(t)
            time.sleep(3)  # 错开启动，避免瞬时内存尖峰
    for t in threads:
        t.join()
    log("全部消融腿结束")


if __name__ == "__main__":
    main()
