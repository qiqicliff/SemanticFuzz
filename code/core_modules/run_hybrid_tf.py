"""SF 第 2 轮：混合两层变异全量跑（TF）。

    L1 sem-mirror（确定性规则，零 LLM）全量 4401 API → 执行 → 归并
    L2 LLM mirror（boundary/type/shape，qwen_80b）→ 执行 → 归并
    双 DB：cov_fresh（空白基线，公平对标 MirrorFuzz 40.7%）
           cov_union（∪ 第 1 轮 37.55%，最优绝对值）

幂等：各层按目录内文件标记跳过，中断后重启自动续跑。
用法（TF venv python）：
    env SF_COV_DIR=<leg>/cov_parts ... python run_hybrid_tf.py
"""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SRC = "/path/to/work/2026/SF/src"
R2 = "/path/to/work/2026/SF/r2"
sys.path.insert(0, SRC)
sys.path.insert(0, R2)

LEG = "/path/to/work/2026/SF/r2/work/full/sf/tensorflow"
OUT = "/path/to/work/2026/SF/r2/work/full/sf2/tensorflow"
LIB = "tensorflow"
N_THREADS = 16
L2_MAX_APIS = int(os.environ.get("L2_MAX_APIS", "4401"))

for d in ("mutated", "fuzz_results", "cov_parts", "cov_fresh", "cov_union"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dir_done(d, n_expected):
    """fused_results.jsonl 行数 >= 期望 case 数视为已执行。"""
    p = os.path.join(d, "fused_results.jsonl")
    if not os.path.exists(p):
        return False
    try:
        n = sum(1 for l in open(p, encoding="utf-8", errors="ignore")
                if l.strip())
    except Exception:
        return False
    return n >= n_expected


def main():
    import sem_mutator
    import fused_fuzz
    from r2core.monitor import merge_coverage

    sem_info = sem_mutator.load_sem_info(LEG)
    seeds_root = os.path.join(LEG, "seeds")
    apis = []
    for api in sorted(os.listdir(seeds_root)):
        d = os.path.join(seeds_root, api)
        if os.path.isdir(d):
            py = sorted(f for f in os.listdir(d) if f.endswith(".py"))
            if py:
                apis.append((api, os.path.join(d, py[0])))
    log(f"L1 候选 API {len(apis)}")

    # ---------- L1 物化 ----------
    t0 = time.time()
    dirs = []
    for api, seed_path in apis:
        out = os.path.join(OUT, "mutated", api.replace(".", "_"))
        os.makedirs(out, exist_ok=True)
        seed_dst = os.path.join(out, "0_seed.py")
        if not os.path.exists(seed_dst):
            shutil.copy(seed_path, seed_dst)
        try:
            code = open(seed_path, encoding="utf-8", errors="replace").read()
            k = sem_mutator.sem_mutate_api(api, code, out, LEG, LIB,
                                           sem_info=sem_info)
        except Exception as e:
            log(f"{api} 变异失败 {type(e).__name__}: {e}")
            k = 0
        dirs.append((api, out, k))
    n_var = sum(k for _, _, k in dirs)
    log(f"L1 物化完成 {n_var} 变体 / {len(dirs)} API，{time.time()-t0:.0f}s")

    # ---------- L1 预算裁剪（每 API 至多 BUDGET 个 case）----------
    budget = int(os.environ.get("SF_BUDGET_CASES", "3"))
    prio = {"c": 0, "t": 1, "t2": 2, "s": 3, "s2": 4, "b": 5}

    def _keep_sems(fns):
        # 保留前 (budget-1) 个变体：优先 constraint>dtype>shape>boundary
        def key(fn):
            m = fn.startswith("sem_") and fn.endswith(".py")
            tag = fn[4] if m else "$"   # sem_{tag}{i}.py
            i = fn.split(".")[0][5:]
            return (prio.get(tag, 99),
                    int(i) if i.isdigit() else 99) if m else (0, "")
        picked = sorted([fn for fn in fns
                       if fn.startswith("sem_") and fn.endswith(".py")],
                      key=key)[:max(0, budget - 1)]
        return set(picked)

    n_kept = n_pruned = 0
    for api, out, k in dirs:
        fns = [f for f in os.listdir(out) if f.endswith(".py")]
        if not any(fn.startswith("sem_") for fn in fns):
            continue
        pruned_dir = os.path.join(out, "pruned")
        keep = _keep_sems(fns)
        for fn in list(fns):
            if fn.startswith("sem_") and fn not in keep:
                os.makedirs(pruned_dir, exist_ok=True)
                shutil.move(os.path.join(out, fn),
                          os.path.join(pruned_dir, fn))
                n_pruned += 1
            else:
                n_kept += 1
        for stale in ("__fused__.py", "fused_results.jsonl"):
            p = os.path.join(out, stale)
            if os.path.exists(p):
                os.remove(p)
    log(f"L1 预算裁剪: 保留 {budget} case/API → 保留变体 {n_kept}，"
        f"移入 pruned/ {n_pruned}")

    # ---------- L1 执行 ----------
    todo = [(out, k + 1) for api, out, k in dirs
            if not dir_done(out, min(k + 1, budget))]   # 预算内完成即跳过
    log(f"L1 待执行目录 {len(todo)}")
    t1 = time.time()

    def _run(chunk):
        try:
            return fused_fuzz.run_batch([(d, os.path.join(OUT,
                                                          "fuzz_results"))
                                         for d, _n in chunk])
        except Exception as e:
            log(f"批失败: {type(e).__name__}: {e}")
            return {}

    chunks = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    with ThreadPoolExecutor(max_workers=N_THREADS) as px:
        futs = [px.submit(_run, c) for c in chunks]
        done = 0
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 50 == 0:
                log(f"L1 执行批 {done}/{len(chunks)}")
    log(f"L1 执行完成，wall {time.time()-t1:.0f}s")
    fused_fuzz.wait_all()

    # ---------- L1 归并（双 DB）----------
    shutil.copy(os.path.join(LEG, "coverage", ".coverage"),
                os.path.join(OUT, "cov_union", ".coverage"))
    m_fresh = merge_coverage(os.path.join(OUT, "cov_parts"),
                             os.path.join(OUT, "cov_fresh"),
                             source=None, do_report=True, blocking=True)
    m_union = merge_coverage(os.path.join(OUT, "cov_parts"),
                             os.path.join(OUT, "cov_union"),
                             source=None, do_report=True, blocking=True)
    log(f"L1 归并 fresh={m_fresh} union={m_union}")
    L1F, L1U = m_fresh, m_union
    json.dump({"L1_fresh": m_fresh, "L1_union": m_union},
              open(os.path.join(OUT, "hybrid_L1.json"), "w"), default=str)

    # ---------- L2 LLM mirror ----------
    import mirror_mutator
    from func_mutator import MAX_LINES  # noqa: F401
    import re as _re
    _untestable = _re.compile(
        r"quantiz|sparse|distribut|tpu|nvidia|mps|xpu|qat|pt2e|onnx|"
        r"_dynamo|profiler|autograd\.function|jit\b", _re.I)
    l2 = []
    for api, out, _k in dirs:
        if len(l2) >= L2_MAX_APIS:
            break
        if _untestable.search(api):
            continue
        if any(fn.startswith("m_") for fn in os.listdir(out)):
            continue
        code = open(os.path.join(out, "0_seed.py"),
                    encoding="utf-8", errors="replace").read()
        l2.append((api, out, code))
    log(f"L2 待物化 {len(l2)} API（LLM mirror）")
    t2 = time.time()
    n_m = 0
    from concurrent.futures import ThreadPoolExecutor as TPE2
    with TPE2(max_workers=16) as px:
        futs = {px.submit(mirror_mutator.mirror_mutate_api, api, code, out,
                          os.path.join(OUT, "fuzz_results"),
                          framework=LIB): api for api, out, code in l2}
        for i, f in enumerate(as_completed(futs)):
            try:
                n_m += f.result() or 0
            except Exception as e:
                log(f"L2 {futs[f]} 失败: {type(e).__name__}: {e}")
            if (i + 1) % 200 == 0:
                log(f"L2 物化 {i+1}/{len(l2)}，累计变体 {n_m}，"
                    f"{time.time()-t2:.0f}s")
    log(f"L2 物化完成 {n_m} 变体，{time.time()-t2:.0f}s，等待执行队列排空")
    fused_fuzz.wait_all()

    # ---------- L2 归并 ----------
    m_fresh = merge_coverage(os.path.join(OUT, "cov_parts"),
                             os.path.join(OUT, "cov_fresh"),
                             source=None, do_report=True, blocking=True)
    m_union = merge_coverage(os.path.join(OUT, "cov_parts"),
                             os.path.join(OUT, "cov_union"),
                             source=None, do_report=True, blocking=True)
    log(f"L2 归并 fresh={m_fresh} union={m_union}")
    json.dump({"L1_fresh": L1F, "L1_union": L1U,
               "L2_fresh": m_fresh, "L2_union": m_union,
               "wall_s": round(time.time() - t0)},
              open(os.path.join(OUT, "hybrid_final.json"), "w"),
              default=str)
    log("HYBRID_DONE")


if __name__ == "__main__":
    main()
