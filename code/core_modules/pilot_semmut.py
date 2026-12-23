"""sem-mirror 试点：N 个 TF API，确定性语义变异 + 融合执行 + 覆盖归并。

用法（TF venv python，env 已含 SF_COV_DIR 等）:
    python pilot_semmut.py <leg_dir> <pilot_dir> [N_APIS]

产出:
    pilot_dir/mutated/<api>/            0_seed.py + sem_*.py + fused_results.jsonl
    pilot_dir/cov_parts/                每 case 覆盖分片
    pilot_dir/cov_pilot/                试点独有覆盖合并（coverage.json）
    pilot_dir/cov_union/                基线 ∪ 试点（coverage.json）
    pilot_dir/pilot_report.json         指标汇总
"""

import glob
import json
import os
import shutil
import sys
import time

SRC = "/path/to/work/2026/SF/src"
R2 = "/path/to/work/2026/SF/r2"
sys.path.insert(0, SRC)
sys.path.insert(0, R2)

LEG = sys.argv[1]
PILOT = sys.argv[2]
N_APIS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
LIB = os.environ.get("SF_LIB", "tensorflow")


def main():
    import sem_mutator
    import semantic_dedup

    mut_root = os.path.join(PILOT, "mutated")
    os.makedirs(mut_root, exist_ok=True)
    sem_info = sem_mutator.load_sem_info(LEG)

    # ---- 1) 选 API：有种子 + 有语义信息，字母序均匀采样 ----
    seeds_root = os.path.join(LEG, "seeds")
    apis = []
    for api in sorted(os.listdir(seeds_root)):
        d = os.path.join(seeds_root, api)
        if not os.path.isdir(d):
            continue
        py = sorted(f for f in os.listdir(d) if f.endswith(".py"))
        if py and api in sem_info:
            apis.append((api, os.path.join(d, py[0])))
    step = max(1, len(apis) // N_APIS)
    chosen = apis[::step][:N_APIS]
    print(f"[pilot] 候选 {len(apis)} API，采样 {len(chosen)}", flush=True)

    # ---- 2) 物化变体 ----
    batch = []
    t0 = time.time()
    n_var = 0
    for api, seed_path in chosen:
        out = os.path.join(mut_root, api.replace(".", "_"))
        os.makedirs(out, exist_ok=True)
        seed_dst = os.path.join(out, "0_seed.py")
        if not os.path.exists(seed_dst):
            shutil.copy(seed_path, seed_dst)
        code = open(seed_path, encoding="utf-8", errors="replace").read()
        try:
            k = sem_mutator.sem_mutate_api(api, code, out, LEG, LIB,
                                           sem_info=sem_info)
        except Exception as e:
            print(f"[pilot] {api} 变异失败: {type(e).__name__}: {e}",
                  flush=True)
            k = 0
        if k:
            batch.append(out)
            n_var += k
    print(f"[pilot] 变体物化 {n_var} 个 / {len(batch)} API，"
          f"耗时 {time.time()-t0:.1f}s", flush=True)

    # ---- 3) 融合执行（fork-per-case + 逐 case 覆盖分片）----
    import fused_fuzz
    fuzz_res = os.path.join(PILOT, "fuzz_results")
    os.makedirs(fuzz_res, exist_ok=True)
    t1 = time.time()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    K = 8
    ok = fail = 0

    def _run(chunk):
        try:
            r = fused_fuzz.run_batch([(d, fuzz_res) for d in chunk])
            return sum(1 for v in (r or {}).values() if v), \
                sum(1 for v in (r or {}).values() if not v)
        except Exception as e:
            print(f"[pilot] 批失败: {type(e).__name__}: {e}", flush=True)
            return 0, len(chunk)

    chunks = [batch[i:i + K] for i in range(0, len(batch), K)]
    with ThreadPoolExecutor(max_workers=8) as px:
        futs = [px.submit(_run, c) for c in chunks]
        for f in as_completed(futs):
            a, b = f.result()
            ok += a
            fail += b
    wall_exec = time.time() - t1
    print(f"[pilot] 执行完成 ok={ok} fail={fail} wall={wall_exec:.0f}s",
          flush=True)

    # ---- 4) 指标聚合 ----
    cases = el = 0
    st = {}
    for d in batch:
        p = os.path.join(d, "fused_results.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            cases += 1
            s = r.get("status")
            st[s] = st.get(s, 0) + 1
            e = r.get("elapsed")
            if isinstance(e, (int, float)) and e >= 0:
                el += e
    from r2core.monitor import merge_coverage
    cov_pilot = os.path.join(PILOT, "cov_pilot")
    cov_union = os.path.join(PILOT, "cov_union")
    os.makedirs(cov_union, exist_ok=True)
    base_cov = os.path.join(LEG, "coverage", ".coverage")
    if os.path.exists(base_cov):
        shutil.copy(base_cov, os.path.join(cov_union, ".coverage"))
    m1 = merge_coverage(os.path.join(PILOT, "cov_parts"), cov_pilot,
                        do_report=True, blocking=True)
    m2 = merge_coverage(os.path.join(PILOT, "cov_parts"), cov_union,
                        do_report=True, blocking=True)
    report = {
        "apis_chosen": len(chosen), "apis_with_variants": len(batch),
        "variants": n_var, "cases_executed": cases, "status_dist": st,
        "exec_wall_s": round(wall_exec, 1),
        "avg_case_s": round(el / cases, 2) if cases else None,
        "pilot_only": m1, "union": m2,
        "baseline": {"covered_lines": 106923, "num_statements": 284717,
                     "percent": 37.55},
        "delta_lines": (m2 or {}).get("covered_lines", 0) - 106923
                       if m2 else None,
    }
    json.dump(report, open(os.path.join(PILOT, "pilot_report.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("PILOT_REPORT", json.dumps(report, ensure_ascii=False, default=str),
          flush=True)


if __name__ == "__main__":
    main()
