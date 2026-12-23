#!/usr/bin/env python
"""RQ4 全量公平消融（2026-11-18 用户裁定）编排。

前提（用户指令）：
  * SF 本体不重跑：PT/TF 与 work/full/sf/{pytorch,tensorflow}（之前对比
    实验的完整 SF 数据）对比；oneflow 无现成全量 SF 数据 → 全量跑一遍。
  * 只跑两个消融体（每库各一腿）：
      sf-direct      (mode no_recombine)：SF gen_prompt 去掉"重组后语义
                    单元"（参数类型/功能交互两槽置空），init_code 与 SF
                    同法（同 _semantic_info + 同 generate_initial_code，
                    temperature=0），其后走与 SF 完全相同的变异
                    （功能变体 + AST 白名单边界变异）+ 独立覆盖率。
      sf-no_boundary (mode no_boundary)：SF 的重组语义种子（原样复用
                    基线腿 seeds/，temperature=0 下逐字节同源），不做
                    AST 边界变异，种子直接作为变体执行 + 独立覆盖率。
  * 公平性：两条消融臂与 SF 基线共用同一份 API 清单与同一份上游
    语义产物（help/extract/decompose[/combos/partition/seeds] 复用自
    基线腿），唯一差异就是被消融的组件。

速度策略：
  * PT/TF 消融臂少 LLM：no_boundary 腿 0 次 LLM 调用（纯执行）；
    direct 腿仅 direct_generate（每 API 2 次 LLM）。
  * oneflow 全量 SF 从头跑（907 API），完成后其两臂同样复用上游。

用法：
  <ORCH_PY> run_sf_ablation_full.py --dry-run
  nohup <ORCH_PY> run_sf_ablation_full.py > <work>/ablfull/orch.log 2>&1 &
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

R2 = "/path/to/work/2026/SF/sf3/r2"
BASE_WORK = "/path/to/work/2026/SF/r2/work"   # 基线（full/sf）所在
ORCH_PY = "/path/to/.conda/envs/FreeFuzz/bin/python"
R2PY = os.path.join(R2, "r2.py")
WORK = os.path.join(R2, "work")                 # r2 默认 WORK_ROOT
TAG = "ablfull"
BASE = os.path.join(BASE_WORK, "full", "sf")   # 基线 SF 腿

sys.path.insert(0, R2)

ALL_LIBS = ["pytorch", "tensorflow", "oneflow"]

SET_SF = [
    "sf_mut_workers=8", "sf_llm_workers=8", "sf_mut_seed_workers=8",
    "sf_batch_dirs=8", "sf_param_cap=16", "sf_func_max=8",
    "sf_ast=1", "sf_ast_whitelist=1", "sf_ast_after_success=1",
    "sf_gen_variants=3",
    "sf_mirror_mutate=1", "sf_mirror_workers=8", "sf_ctx_mutate=1",
    "sf_func2=1", "sf_func2_workers=8",
    "sf_direct_fork=0",
    "mem_floor_mb=24000", "child_as_gb=24",
]
# no_boundary 腿：纯执行无 LLM，加大变异执行并发
SET_NB = [s if not s.startswith("sf_mut_workers") else "sf_mut_workers=16"
          for s in SET_SF]


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def leg_dir(method, lib):
    return os.path.join(WORK, TAG, method, lib)


def _copy(src, dst):
    if os.path.exists(dst):
        return
    shutil.copy2(src, dst)


def _hlink_tree(src, dst):
    """整树硬链接（只读产物用；不占额外磁盘）。已存在则跳过。"""
    if os.path.exists(dst):
        return
    os.makedirs(dst, exist_ok=True)
    rc = subprocess.run(["cp", "-al", src + os.sep + ".", dst + os.sep],
                        capture_output=True)
    if rc.returncode != 0:
        log(f"[hlink] 失败 {src} -> {dst}: {rc.stderr[:200]!r}")
        raise SystemExit(1)


def read_planned(base_lib):
    """基线腿的 API 清单（公平消融 = 同一清单）。"""
    p_txt = os.path.join(BASE, base_lib, "apis_planned.txt")
    if os.path.exists(p_txt):
        with open(p_txt, encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]
    p_js = os.path.join(BASE, base_lib, "apis_planned.json")
    d = json.load(open(p_js, encoding="utf-8"))
    return list(d["apis"])


def read_planned_from_leg(leg):
    p = os.path.join(leg, "apis_planned.txt")
    with open(p, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def dataset_names(lib):
    from r2core.dataset import Dataset
    return Dataset(lib).names


def write_apis_file(lib, apis):
    d = os.path.join(WORK, TAG, "apis")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"apis_{lib}.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(apis) + "\n")
    meta = {"lib": lib, "n": len(apis),
            "source": (f"work/full/sf/{lib}（基线 SF 腿同一清单，公平消融）"
                       if lib != "oneflow"
                       else "oneflow 数据集全量（907）"),
            "saved_at": now_str()}
    with open(os.path.join(d, f"meta_{lib}.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return p


def make_state(leg, method, lib, done_stages, note):
    st = {
        "method": method, "lib": lib,
        "created": now_str(), "updated": now_str(),
        "globals": {
            name: {"status": "done", "t": now_str(), "note": note}
            for name in done_stages
        },
        "apis": {},
        "counters": {},
    }
    with open(os.path.join(leg, "state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def state_globals(leg):
    try:
        st = json.load(open(os.path.join(leg, "state.json"),
                            encoding="utf-8"))
        gl = st.get("globals") or {}
        return {k: v.get("status") for k, v in gl.items()}
    except Exception:
        return {}


def leg_finished(leg):
    if os.path.exists(os.path.join(leg, "result.json")):
        return True
    gl = state_globals(leg)
    return gl.get("sf_pipeline") == "done"


def prepop_direct(src_leg, lib, note, marker_name):
    """sf-direct 腿：复用 src_leg 的 help/extract/decompose（其余照跑）。"""
    leg = leg_dir("sf-direct", lib)
    marker = os.path.join(leg, marker_name)
    if os.path.exists(marker):
        return
    os.makedirs(leg, exist_ok=True)
    for fn in ("help.jsonl", "extract.jsonl", "decompose.jsonl"):
        _copy(os.path.join(src_leg, fn), os.path.join(leg, fn))
    make_state(leg, "sf-direct", lib,
               ["help", "extract", "decompose"], note)
    open(marker, "w").write(now_str() + "\n")
    log(f"[prepop] sf-direct/{lib} 上游已复用自 {src_leg}")


def prepop_nobound(src_leg, lib, apis, note, marker_name):
    """sf-no_boundary 腿：复用 src_leg 全部上游 + seeds（0 次 LLM）。"""
    leg = leg_dir("sf-no_boundary", lib)
    marker = os.path.join(leg, marker_name)
    if os.path.exists(marker):
        return
    os.makedirs(leg, exist_ok=True)
    for fn in ("help.jsonl", "extract.jsonl", "decompose.jsonl",
               "combos.jsonl", "partition.jsonl"):
        _copy(os.path.join(src_leg, fn), os.path.join(leg, fn))
    _hlink_tree(os.path.join(src_leg, "seeds"), os.path.join(leg, "seeds"))
    dm = {a.replace(".", "_"): a for a in apis}
    with open(os.path.join(leg, "dir_map.json"), "w",
              encoding="utf-8") as f:
        json.dump(dm, f, ensure_ascii=False)
    make_state(leg, "sf-no_boundary", lib,
               ["help", "extract", "decompose", "combos", "partition",
                "generate"], note)
    open(marker, "w").write(now_str() + "\n")
    log(f"[prepop] sf-no_boundary/{lib} 上游+seeds 已复用自 {src_leg}")


def run_r2(method, lib, apis_file, sets, log_path):
    cmd = [ORCH_PY, R2PY, "run", "--method", method, "--lib", lib,
           "--tag", TAG]
    if apis_file:
        cmd.extend(["--apis-file", apis_file])
    for s in sets:
        cmd.extend(["--set", s])
    log(f"  [r2] {method}/{lib} -> {log_path}")
    with open(log_path, "ab") as lf:
        lf.write(("\n==== %s run %s/%s ====\n"
                  % (time.strftime("%F %T"), method, lib)).encode())
        lf.flush()
        return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                cwd=R2, start_new_session=True)


def wait_until(pred, what, timeout_s, poll_s=60):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if pred():
                log(f"[wait] {what} 完成（{int(time.time()-t0)}s）")
                return True
        except Exception:
            pass
        time.sleep(poll_s)
    log(f"[wait] {what} 超时（{timeout_s}s）")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(ALL_LIBS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-of-full", action="store_true",
                    help="oneflow 全量 SF 已完成时跳过")
    a = ap.parse_args()
    libs = [x for x in a.libs.split(",") if x]
    os.makedirs(WORK, exist_ok=True)
    log_dir = os.path.join(WORK, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log(f"ablfull 编排启动（tag={TAG}，基线={BASE}）")

    procs = {}

    # ---- Phase A：PT/TF 两臂（复用基线）+ oneflow 全量 SF ----
    for lib in libs:
        if lib == "oneflow":
            continue
        apis = read_planned(lib)
        apis_file = write_apis_file(lib, apis)
        log(f"[{lib}] API 清单 {len(apis)} 个（=基线清单）")
        if a.dry_run:
            continue
        prepop_direct(os.path.join(BASE, lib), lib,
                      f"prepopulated from full/sf/{lib}（公平消融：同上游）",
                      ".prepop_direct.done")
        prepop_nobound(os.path.join(BASE, lib), lib, apis,
                       (f"prepopulated from full/sf/{lib}（同上游+同种子；"
                        f"只跑 execute_seeds，公平消融=无 AST 边界变异）"),
                       ".prepop_nobound.done")
        if not leg_finished(leg_dir("sf-direct", lib)):
            procs[f"sf-direct/{lib}"] = run_r2(
                "sf-direct", lib, apis_file, SET_SF,
                os.path.join(log_dir, f"sf_direct_{lib}.log"))
        if not leg_finished(leg_dir("sf-no_boundary", lib)):
            procs[f"sf-no_boundary/{lib}"] = run_r2(
                "sf-no_boundary", lib, apis_file, SET_NB,
                os.path.join(log_dir, f"sf_noboundary_{lib}.log"))

    # oneflow 全量 SF（从头，全 907 API）
    leg_of = leg_dir("sf", "oneflow")
    os.makedirs(leg_of, exist_ok=True)
    if not a.skip_of_full and not leg_finished(leg_of):
        if a.dry_run:
            log("[oneflow] 将全量跑 SF（907 API，从头）")
        else:
            apis_of = write_apis_file("oneflow", dataset_names("oneflow"))
            procs["sf/oneflow"] = run_r2("sf", "oneflow", None, SET_SF,
                                          os.path.join(log_dir,
                                                       "sf_oneflow_full.log"))

    if a.dry_run:
        log("[dry-run] 完成（未启动 r2）")
        return

    # ---- Phase B：等 oneflow 全量 SF 完成 -> 复用其上游跑两臂 ----
    if "sf/oneflow" in procs:
        ok = wait_until(lambda: leg_finished(leg_of),
                        "oneflow 全量 SF", timeout_s=21 * 86400,
                        poll_s=120)
        if ok:
            src = leg_of
            apis_of = read_planned_from_leg(src)
            prepop_direct(src, "oneflow",
                          "prepopulated from ablfull/sf/oneflow（同上游）",
                          ".prepop_direct.done")
            prepop_nobound(src, "oneflow", apis_of,
                           ("prepopulated from ablfull/sf/oneflow"
                            "（同上游+同种子；只跑 execute_seeds）"),
                           ".prepop_nobound.done")
            for m, sets, name in (
                    ("sf-direct", SET_SF, "sf_direct_oneflow.log"),
                    ("sf-no_boundary", SET_NB,
                     "sf_noboundary_oneflow.log")):
                if not leg_finished(leg_dir(m, "oneflow")):
                    procs[f"{m}/oneflow"] = run_r2(
                        m, "oneflow", None, sets,
                        os.path.join(log_dir, name))
        else:
            log("[phase-b] oneflow 全量 SF 未完成，其两臂未启动")

    # ---- 收尾：等全部结束 ----
    t0 = time.time()
    for name, p in list(procs.items()):
        rc = p.wait()
        log(f"[done] {name} rc={rc}（总耗时 {int(time.time()-t0)}s）")
    log("ablfull 全部结束")
    summary = {
        "finished_at": now_str(),
        "legs": {
            f"{m}/{lib}": {
                "dir": leg_dir(m, lib),
                "result": os.path.join(leg_dir(m, lib), "result.json"),
            } for lib in libs for m in
            (["sf", "sf-direct", "sf-no_boundary"] if lib == "oneflow"
             else ["sf-direct", "sf-no_boundary"])
        },
        "baselines": {
            "sf/pytorch": os.path.join(BASE, "pytorch", "result.json"),
            "sf/tensorflow": os.path.join(BASE, "tensorflow",
                                          "result.json"),
        },
    }
    with open(os.path.join(WORK, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log(f"摘要写入 {os.path.join(WORK, 'summary.json')}")


if __name__ == "__main__":
    main()
