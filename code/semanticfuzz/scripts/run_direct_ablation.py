#!/usr/bin/env python
"""RQ4 公平消融（无 AST 版）编排：

  A 臂  sf-no_recombine @ tag=abl      : direct 种子（SF 提示词，仅去掉
       "组合后语义"：参数类型={}、功能交互=空）+ 功能/语义变异
       （mirror + fctx + func2）。无 AST。
  B 臂  sf-no_recombine @ tag=abl_bare : 与 A 逐字节相同的 direct 种子
       （从 A 预置）+ 无功能/语义变异 + 无 AST。

  两臂种子完全一致（同一 prompt、同一 init_code、temperature=0），唯一
  差别 = 是否叠加功能/语义变异。三库并行，每库内 A -> B 串行。

  公平性保证：
    * A、B 共用同一份 100-API 步长抽样清单（apis_{lib}.txt）；
    * B 的 extract/decompose/direct_generate 预置 done，worker 直接进
      mutate 执行阶段（无 LLM 调用）；
    * 两臂均 sf_ast=0（整段跳过 Phase B，不生成 zz 变体）。

用法：
  <ORCH_PY> run_direct_ablation.py --dry-run
  <ORCH_PY> run_direct_ablation.py            # 全量（后台 nohup）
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
ABL_A = os.path.join(R2, "work", "abl")         # A 臂 tag
ABL_B = os.path.join(R2, "work", "abl_bare")    # B 臂 tag
METHOD = "sf-no_recombine"
ORCH_PY = "/path/to/.conda/envs/FreeFuzz/bin/python"
R2PY = os.path.join(R2, "r2.py")

sys.path.insert(0, R2)

ALL_LIBS = ["pytorch", "tensorflow", "oneflow"]
STAGE_JSONL = ["help", "extract", "decompose"]
PRE_STAGES_B = ["help", "extract", "decompose", "direct_generate"]

# 资源控制（与 9 腿消融相同基线；sf_ast 两臂均关）
SET_COMMON = [
    "sf_mut_workers=8",
    "sf_llm_workers=8",
    "sf_mut_seed_workers=8",
    "sf_batch_dirs=8",
    "sf_param_cap=16",
    "sf_func_max=8",
    "sf_ast=0",
    "mem_floor_mb=24000",
    "child_as_gb=24",
]
# A 臂：保留功能/语义变异
SET_A = ["sf_mirror_mutate=1", "sf_mirror_workers=4",
         "sf_ctx_mutate=1", "sf_func2=1", "sf_func2_workers=4"]
# B 臂：裸种子（无功能/语义变异）
SET_B = ["sf_mirror_mutate=0", "sf_ctx_mutate=0", "sf_func2=0"]


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sampled_apis(lib, n):
    from r2core.dataset import Dataset
    return Dataset(lib).select(sample=n)


def write_apis_file(lib, apis):
    d = os.path.join(ABL_A, "apis")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"apis_{lib}.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(apis) + "\n")
    return p


def leg_direct_done(leg_dir):
    """A 腿 direct_generate 阶段是否 done（B 预置的前置条件）。"""
    try:
        st = json.load(open(os.path.join(leg_dir, "state.json")))
        rec = (st.get("globals") or {}).get("direct_generate") or {}
        return rec.get("status") == "done"
    except Exception:
        return False


def prepopulate_b(src_leg, dst_leg, lib, apis):
    """把 A 腿的 direct 种子（逐字节）+ 阶段 jsonl 预置到 B 腿，并预标记
    help/extract/decompose/direct_generate 为 done，使 B 直接进 mutate。"""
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
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    state = {
        "method": METHOD, "lib": lib,
        "created": now, "updated": now,
        "globals": {st: {"status": "done", "t": now,
                         "note": "prepopulated from arm A (direct seeds)"}
                    for st in PRE_STAGES_B},
        "apis": {}, "counters": {},
    }
    with open(os.path.join(dst_leg, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    return n_copied


def run_leg(tag, lib, apis_file, extra_sets, logpath):
    cmd = [ORCH_PY, R2PY, "run", "--method", METHOD, "--lib", lib,
           "--tag", tag, "--apis-file", apis_file]
    for s in SET_COMMON + extra_sets:
        cmd += ["--set", s]
    log(f"[start] arm({tag}) {lib}  -> {cmd}")
    with open(logpath, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                 f"arm({tag}) {lib} =====\n")
        try:
            r = subprocess.run(cmd, cwd=R2, stdout=lf,
                                stderr=subprocess.STDOUT)
            log(f"[done] arm({tag}) {lib} rc={r.returncode}")
        except Exception as e:
            log(f"[error] arm({tag}) {lib}: {type(e).__name__}: {e}")
            lf.write(f"\n[orchestrator error] {type(e).__name__}: {e}\n")


def lane(lib, n, log_dir, dry):
    apis = sampled_apis(lib, n)
    apis_file = write_apis_file(lib, apis)
    log(f"[{lib}] 选定 {len(apis)} 个 API -> {apis_file}")
    leg_a = os.path.join(ABL_A, METHOD, lib)
    leg_b = os.path.join(ABL_B, METHOD, lib)
    os.makedirs(leg_a, exist_ok=True)
    os.makedirs(leg_b, exist_ok=True)
    if dry:
        log(f"[dry] {lib}: A={leg_a}  B={leg_b}")
        return
    # A 臂（含 LLM 种子生成 + 功能/语义变异）
    if not os.path.exists(os.path.join(leg_a, "result.json")):
        run_leg("abl", lib, apis_file, SET_A,
                os.path.join(log_dir, f"A_direct_{lib}.log"))
    else:
        log(f"[{lib}] A 已有 result.json，跳过")
    # B 臂：从 A 预置种子后裸跑
    if os.path.exists(os.path.join(leg_b, "result.json")):
        log(f"[{lib}] B 已有 result.json，跳过")
    elif not leg_direct_done(leg_a):
        log(f"[{lib}] A 的 direct_generate 未 done，B 跳过")
    else:
        k = prepopulate_b(leg_a, leg_b, lib, apis)
        log(f"[{lib}] B 预置 {k}/{len(apis)} 个 API direct 种子（逐字节同 A）")
        run_leg("abl_bare", lib, apis_file, SET_B,
                os.path.join(log_dir, f"B_direct_bare_{lib}.log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--libs", default=",".join(ALL_LIBS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    libs = [x for x in a.libs.split(",") if x]
    log_dir = os.path.join(ABL_A, "logs")
    os.makedirs(log_dir, exist_ok=True)
    if a.dry_run:
        for lib in libs:
            lane(lib, a.n, log_dir, dry=True)
        log("[dry-run] 完成（未启动 r2）")
        return
    threads = []
    for lib in libs:
        t = threading.Thread(target=lane, args=(lib, a.n, log_dir, False))
        t.start()
        threads.append(t)
        time.sleep(3)
    for t in threads:
        t.join()
    log("全部公平消融腿结束")


if __name__ == "__main__":
    main()
