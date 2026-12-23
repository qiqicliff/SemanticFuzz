#!/usr/bin/env python
"""SF vs SF-Direct（RQ4：纯"语义分解重组"消融）编排 —— 全新从头跑。

每库（三库并行）两条腿：

  SF 腿        work/abl2/sf/<lib>        (method=sf, mode=full, sf_direct_fork=1)
      = SF 最新版逻辑：组合种子 × 功能变体（mirror/fctx/func2）→ 只对
        运行正常的代码做 AST 边界变异（AST 永远最后；白名单 = 输入点 API
        + 被测目标 DL API 的参数，assig_*/赋值点不变异）；
        完成后在同腿内 direct_fork 分叉：SF gen_prompt 去掉"重组后语义
        单元"（参数类型/功能交互两槽置空，其余逐字一致）重新生成
        direct 种子 → 相同变异 → 覆盖率独立（cov_parts_direct/）。
  SF-Direct 腿 work/abl2/sf-direct/<lib> (method=sf-direct, 报告腿)
      = SF 腿完成后把 fork 产物（fork 覆盖率数据 + fork 变体分类文件 +
        变体计数）预置进来，driver 直接产出 SF-Direct 臂的
        result.json / coverage.json（不再耗 LLM、不重跑）。

公平性保证：
  * 两臂共用同一份 100 个随机 API（random.Random(42)，清单+种子已存档
    apis/ 目录）；
  * SF-Direct 与 SF 的提示词差异仅"重组后语义单元"两槽（参数类型->{}、
    功能交互->空）；init_code（同 LLM 调用、temperature=0）/语法约束/
    强制要求/断言策略全部一致；
  * 变异管线完全一致：功能变体（mirror/fctx/func2）+ AST 白名单边界
    变异（同成功门控、同参数上限）；
  * 覆盖率分别收集：SF 腿 cov_parts = SF 主路径；SF-Direct = fork 路径。

用法：
  <ORCH_PY> run_sf_direct_ablation.py --dry-run
  <ORCH_PY> run_sf_direct_ablation.py            # 全量（nohup 后台）
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

R2 = "/path/to/work/2026/SF/sf3/r2"
TAG = "abl2"
ORCH_PY = "/path/to/.conda/envs/FreeFuzz/bin/python"
R2PY = os.path.join(R2, "r2.py")
WORK = os.path.join(R2, "work", TAG)
RNG_SEED = 42          # 随机 100 API 的固定种子（可复现）
MAX_R2_ATTEMPTS = 20   # SF 腿 r2 run 最大启动次数（每次内部再重试 worker）

sys.path.insert(0, R2)

ALL_LIBS = ["pytorch", "tensorflow", "oneflow"]

SET_SF = [
    "sf_mut_workers=8", "sf_llm_workers=8", "sf_mut_seed_workers=8",
    "sf_batch_dirs=8", "sf_param_cap=16", "sf_func_max=8",
    "sf_ast=1", "sf_ast_whitelist=1", "sf_ast_after_success=1",
    "sf_gen_variants=3",
    "sf_mirror_mutate=1", "sf_mirror_workers=4", "sf_ctx_mutate=1",
    "sf_func2=1", "sf_func2_workers=4",
    "sf_direct_fork=1",
    "mem_floor_mb=24000", "child_as_gb=24",
]
# SF-Direct 报告腿：与 SF 相同资源参数（口径一致）
SET_D = [s for s in SET_SF if not s.startswith("sf_direct_fork")]
SET_D.append("sf_direct_fork=0")


def SET_SF_MAX_PART(max_partitions):
    s = [x for x in SET_SF if not x.startswith("max_partitions_per_api")]
    if max_partitions and max_partitions != 128:
        s.append(f"max_partitions_per_api={max_partitions}")
    return s


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def leg_dir(method, lib):
    return os.path.join(WORK, method, lib)


def random_apis(lib, n):
    from r2core.dataset import Dataset
    names = Dataset(lib).names
    rnd = random.Random(RNG_SEED)
    return sorted(set(rnd.sample(names, min(n, len(names)))))


def write_apis_file(lib, apis):
    d = os.path.join(WORK, "apis")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"apis_{lib}.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(apis) + "\n")
    meta = {"lib": lib, "n": len(apis), "rng_seed": RNG_SEED,
            "mode": "random.sample + sorted",
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "apis": apis}
    with open(os.path.join(d, f"meta_{lib}.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return p


def _globals_done(state_path, *names):
    try:
        st = json.load(open(state_path))
        gl = st.get("globals") or {}
        return all(gl.get(n, {}).get("status") == "done" for n in names)
    except Exception:
        return False


def sf_fork_done(leg):
    return _globals_done(os.path.join(leg, "state.json"),
                         "generate", "mutate", "direct_fork")


def result_done(leg):
    return os.path.exists(os.path.join(leg, "result.json"))


def run_r2(method, lib, apis_file, sets, log_path, dry):
    cmd = [ORCH_PY, R2PY, "run", "--method", method, "--lib", lib,
           "--tag", TAG, "--apis-file", apis_file]
    for s in sets:
        cmd.append(f"--set {s}") if False else cmd.extend(["--set", s])
    log(f"  [r2] {method}/{lib} -> {log_path}")
    if dry:
        return 0
    with open(log_path, "ab") as lf:
        lf.write(("\n==== %s run %s/%s ====\n"
                  % (time.strftime("%F %T"), method, lib)).encode())
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                             cwd=R2)
        p.wait()
        return p.returncode


# ---------------------------------------------------------------------------
# SF-Direct 报告腿预置
# ---------------------------------------------------------------------------
CATS = ("success", "exception", "runerror", "runcrash", "timeout")


def _fork_dirs(leg_sf, lib, apis_set):
    """SF 腿 fork 目录 -> 真实 API 名。

    目录名（api__cN_direct）里 API 的点号已被替换为下划线，且 API 名本身
    可能含下划线（如 torch.nn.utils.clip_grad），反推会破坏 API 名。用
    SF 腿 dir_map.json（key=api__cN+_direct -> 真实带点 API 名，由
    stage_mutate / stage_direct_fork 落盘）作权威映射。
    """
    mut_root = os.path.join(leg_sf, f"mutated_codes_{lib}")
    out = {}
    if not os.path.isdir(mut_root):
        return out
    dm = {}
    try:
        dm = json.load(open(os.path.join(leg_sf, "dir_map.json"),
                            encoding="utf-8")) or {}
    except Exception:
        dm = {}
    for name in sorted(os.listdir(mut_root)):
        d = os.path.join(mut_root, name)
        if not (os.path.isdir(d) and name.endswith("_direct")):
            continue
        _base = name[:-len("_direct")]      # 去掉 _direct 后缀
        api_name = dm.get(_base)            # dir_map: key=api__cN -> 真实 API
        if api_name is None or api_name not in apis_set:
            continue
        out[name] = api_name
    return out


def _case_lines(d):
    """某变体目录的 (case -> (status, detail))，取最后一条记录。"""
    rj = os.path.join(d, "fused_results.jsonl")
    final = {}
    if not os.path.exists(rj):
        return final
    with open(rj, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ci = rec.get("case")
            if isinstance(ci, int):
                final[ci] = (rec.get("status", "exception"),
                             str(rec.get("detail", "")))
    return final


def prepopulate_direct(leg_sf, leg_d, lib, apis, log_path):
    """把 SF 腿的 fork 产物预置到 SF-Direct 报告腿。"""
    os.makedirs(leg_d, exist_ok=True)
    apis_set = set(apis)
    fdirs = _fork_dirs(leg_sf, lib, apis_set)

    # 1) dir_map.json
    dir_map = {name: api for name, api in fdirs.items()}
    with open(os.path.join(leg_d, "dir_map.json"), "w",
              encoding="utf-8") as f:
        json.dump(dir_map, f, ensure_ascii=False, indent=1)

    # 2) fuzz_results/{cat}.txt（只取 fork 目录）
    fr = os.path.join(leg_d, "fuzz_results")
    os.makedirs(fr, exist_ok=True)
    per_cat = {c: [] for c in CATS}
    for name in sorted(fdirs):
        d = os.path.join(leg_sf, f"mutated_codes_{lib}", name)
        try:
            paths = sorted(p for p in os.listdir(d)
                           if p.endswith(".py") and p != "__fused__.py")
        except OSError:
            continue
        for ci, (status, detail) in _case_lines(d).items():
            if ci < 0 or ci >= len(paths):
                continue
            tag = {"success": "Success",
                   "timeout": "Timeout"}.get(status, detail)
            line = (f"{os.path.abspath(os.path.join(d, paths[ci]))}{{{tag}}}"
                    .replace("\r", " ").replace("\n", "\\n"))
            per_cat[status].append(line)
    for cat in CATS:
        with open(os.path.join(fr, f"{cat}.txt"), "w",
                  encoding="utf-8") as f:
            for line in per_cat[cat]:
                f.write(line + "\n")

    # 3) 覆盖率数据：fork 的 cov_parts_direct 分片 -> 本腿 cov_parts
    #    （driver 随后 merge 出 coverage.json）。旧版 fork 曾把分片 merge
    #    进 coverage_direct/.coverage 后删片：分片为空时用合并数据文件兜底。
    src_cov = os.path.join(leg_sf, "cov_parts_direct")
    dst_cov = os.path.join(leg_d, "cov_parts")
    os.makedirs(dst_cov, exist_ok=True)
    for fn in list(os.listdir(dst_cov)):
        if fn.startswith(".coverage"):
            try:
                os.remove(os.path.join(dst_cov, fn))
            except OSError:
                pass
    n_shards = 0
    if os.path.isdir(src_cov):
        for fn in os.listdir(src_cov):
            if fn.startswith(".coverage"):
                shutil.copy2(os.path.join(src_cov, fn),
                             os.path.join(dst_cov, fn))
                n_shards += 1
    if n_shards == 0:
        # 兜底：fork 已把分片合并进 coverage_direct/.coverage 并删片
        # （旧版）——用合并数据文件作为单一分片
        src_combined = os.path.join(leg_sf, "coverage_direct", ".coverage")
        if os.path.exists(src_combined):
            shutil.copy2(src_combined,
                         os.path.join(dst_cov, ".coverage.direct_combined"))
            n_shards += 1

    # 4) 变体计数（.py 文件，不含 __fused__.py）
    n_var = 0
    for name in fdirs:
        d = os.path.join(leg_sf, f"mutated_codes_{lib}", name)
        try:
            n_var += sum(1 for fn in os.listdir(d)
                         if fn.endswith(".py") and fn != "__fused__.py")
        except OSError:
            pass

    # 5) state.json：全部阶段 done（报告腿不跑 worker）
    now = time.time()
    st = {
        "method": "sf-direct", "lib": lib,
        "created": now, "updated": now,
        "globals": {
            name: {"status": "done", "t": now,
                   "note": "prepopulated from SF leg direct_fork"}
            for name in ("help", "extract", "decompose", "direct_generate",
                         "direct_fork", "mutate", "sf_pipeline")
        },
        "apis": {a: {"direct_fork": "done"} for a in apis},
        "counters": {"variants": n_var},
    }
    with open(os.path.join(leg_d, "state.json"), "w",
              encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    with open(log_path, "ab") as lf:
        lf.write(("==== %s prepopulate sf-direct/%s: %d 个 fork 目录, "
                  "%d 个变体 ====\n"
                  % (time.strftime("%F %T"), lib, len(fdirs), n_var)
                  ).encode())
    return len(fdirs), n_var


def lane(lib, n, log_dir, dry, max_partitions=128):
    log(f"[{lib}] 开始（random seed={RNG_SEED}, n={n}）")
    apis = random_apis(lib, n)
    log(f"[{lib}] 选中 {len(apis)} 个随机 API")
    apis_file = write_apis_file(lib, apis)
    leg_sf = leg_dir("sf", lib)
    leg_d = leg_dir("sf-direct", lib)
    os.makedirs(os.path.dirname(leg_sf), exist_ok=True)
    log_sf = os.path.join(log_dir, f"sf_{lib}.log")
    log_d = os.path.join(log_dir, f"sf_direct_{lib}.log")

    # ---- SF 腿（跑到 fork 完成）----
    if not sf_fork_done(leg_sf):
        rc = 0
        for attempt in range(1, MAX_R2_ATTEMPTS + 1):
            rc = run_r2("sf", lib, apis_file, SET_SF_MAX_PART(max_partitions), log_sf, dry)
            if sf_fork_done(leg_sf):
                break
            log(f"[{lib}] SF 腿尝试 {attempt} rc={rc}，fork 未完成，重试")
        if not sf_fork_done(leg_sf):
            log(f"[{lib}] [ERROR] SF 腿 fork 未完成（rc={rc}），停止本库")
            return
    log(f"[{lib}] SF 腿完成（含 direct_fork）")

    # ---- SF-Direct 报告腿 ----
    if not result_done(leg_d):
        prepopulate_direct(leg_sf, leg_d, lib, apis, log_d)
        rc = run_r2("sf-direct", lib, apis_file, SET_D, log_d, dry)
        log(f"[{lib}] SF-Direct 报告腿 rc={rc}")
    log(f"[{lib}] 完成: SF={os.path.join(leg_sf, 'result.json')} "
        f"SF-Direct={os.path.join(leg_d, 'result.json')}")


def main():
    global TAG, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--libs", default=",".join(ALL_LIBS))
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--max-partitions", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    TAG = a.tag
    WORK = os.path.join(R2, "work", TAG)
    libs = [x for x in a.libs.split(",") if x]
    log_dir = os.path.join(WORK, "logs")
    os.makedirs(log_dir, exist_ok=True)
    if a.dry_run:
        for lib in libs:
            lane(lib, a.n, log_dir, dry=True, max_partitions=a.max_partitions)
        log("[dry-run] 完成（未启动 r2）")
        return
    threads = []
    for lib in libs:
        t = threading.Thread(target=lane, args=(lib, a.n, log_dir, False),
                             name=f"lane-{lib}")
        t.start()
        threads.append(t)
        time.sleep(3)
    for t in threads:
        t.join()
    log("全部 SF/SF-Direct 消融腿结束")


if __name__ == "__main__":
    main()
