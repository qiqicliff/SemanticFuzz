#!/usr/bin/env python
"""对指定轮次（round2/round3）并行跑 dsv4 + gpt 纯 LLM 臂（与 round1 同口径），
随后逐腿覆盖率重放。GLM 放弃（网关不可用）。
用法: python3 run_rounds.py --rounds 2,3 [--workers-dsv4 4] [--workers-gpt 3]
"""
import argparse, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = "/home/zhourongkui/work/2026/SF/sf3/r2"
ORCH = "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python"
WORK = os.path.join(ROOT, "work")
LOGS = os.path.join(ROOT, "runlogs")
SAMPLES = os.path.join(ROOT, "samples", "pytorch")
ARMS = [("al-dsv4", "dsv4", 4), ("al-gpt", "gpt", 3)]

_LOCK = threading.Lock()


def log(m):
    with _LOCK:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def leg_dir(tag, method):
    return os.path.join(WORK, tag, method, "pytorch")


def load(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def leg_done(leg):
    r = load(os.path.join(leg, "result.json"), {}) or {}
    return r.get("status") == "completed"


def wait_sf(tag):
    leg = leg_dir(tag, "sf")
    t0 = time.time()
    while not leg_done(leg):
        if time.time() - t0 > 4 * 3600:
            raise SystemExit(f"wait SF {tag} timeout")
        time.sleep(15)
    r = load(os.path.join(leg, "result.json"), {}) or {}
    log(f"SF {tag} done programs={r.get('programs')} sec={r.get('seconds')} "
        f"tok={(r.get('tokens') or {}).get('total')}")


def targets_for(tag, rnd):
    out = os.path.join(SAMPLES, f"round{rnd}.targets.json")
    if not os.path.exists(out):
        r = subprocess.run(
            [ORCH, os.path.join(ROOT, "scripts", "extract_targets.py"),
             "--sf-leg", leg_dir(tag, "sf"), "--out", out,
             "--max-files-per-api", "16"], capture_output=True, text=True)
        log(f"targets {tag} rc={r.returncode}: {r.stdout.strip()}")
        if r.returncode != 0:
            raise SystemExit(f"targets failed {tag}: {r.stderr[:300]}")
    return out


def run_arm(tag, rnd, method, backend, workers, targets):
    leg = leg_dir(tag, method)
    if leg_done(leg):
        log(f"{tag}/{method} already done")
        return True
    r = subprocess.run(
        [ORCH, os.path.join(ROOT, "scripts", "prepop_from_sf.py"),
         "--src", leg_dir(tag, "sf"), "--dst", leg,
         "--method", method, "--lib", "pytorch"],
        capture_output=True, text=True)
    if r.returncode != 0:
        log(f"{tag}/{method} prepop fail: {r.stdout} {r.stderr[:200]}")
        return False
    apis = os.path.join(SAMPLES, f"round{rnd}.txt")
    cmd = [ORCH, os.path.join(R2, "r2.py"), "run",
           "--method", method, "--lib", "pytorch",
           "--work", WORK, "--tag", tag, "--apis-file", apis]
    for s in ["sf_mut_workers=2", "sf_batch_dirs=2", "sf_func2=0",
              "sf_mirror_mutate=0", "sf_ctx_mutate=0", "sf_ast=0",
              "sf_param_cap=16", "sf_api_timeout_s=420",
              "mem_floor_mb=16000", "child_as_gb=16",
              "sf_fuzz_timeout_s=60", "sf_stall_timeout_s=1800",
              f"sf_llm_workers={workers}"]:
        cmd += ["--set", s]
    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "LLM_ABL_BACKEND": backend,
        "SF_LLM_MATCH_VARIANTS": "1",
        "SF_LLM_TEMPERATURE": "0.7",
        "SF_LLM_SEED_MUTATE": "0",
        "SF_LLM_TARGETS_FILE": targets,
        "SF_LLM_TEMPLATE_PROMPT": "1",
        "SF_LLM_KEEP_PROMPTS": "1",
        "SF_LLM_MAX_TOPPUP": "4",
    })
    logf = os.path.join(LOGS, f"{method}_{tag}.log")
    log(f"start {tag}/{method} backend={backend} workers={workers}")
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {tag}/{method} =====\n")
        lf.flush()
        p = subprocess.Popen(cmd, env=env, stdout=lf,
                             stderr=subprocess.STDOUT, cwd=R2,
                             start_new_session=True)
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > 8 * 3600:
                try: os.killpg(os.getpgid(p.pid), 9)
                except Exception: pass
                log(f"{tag}/{method} timeout")
                return False
            time.sleep(10)
        rc = p.returncode
    ok = leg_done(leg)
    r = load(os.path.join(leg, "result.json"), {}) or {}
    log(f"end {tag}/{method} rc={rc} ok={ok} programs={r.get('programs')} "
        f"cov={(r.get('coverage') or {}).get('percent')} "
        f"tok={(r.get('tokens') or {}).get('total')} sec={r.get('seconds')}")
    return ok


def measure(tag, rnd, method):
    leg = leg_dir(tag, method)
    op = os.path.join(ROOT, "results", f"{tag}_{method}_cov.json")
    if os.path.exists(op):
        return load(op, {})
    r = subprocess.run(
        [ORCH, os.path.join(ROOT, "scripts", "measure_legs_cov.py"),
         "--legs", leg, "--lib", "pytorch", "--out", op,
         "--workers", "6", "--timeout", "180"],
        capture_output=True, text=True)
    log(f"cov {tag}/{method} rc={r.returncode}: {r.stdout.strip()[-160:]}")
    return load(op, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="2,3")
    ap.add_argument("--workers-dsv4", type=int, default=4)
    ap.add_argument("--workers-gpt", type=int, default=3)
    args = ap.parse_args()
    rounds = [int(x) for x in args.rounds.split(",") if x.strip()]
    wmap = {"dsv4": args.workers_dsv4, "gpt": args.workers_gpt}
    os.makedirs(LOGS, exist_ok=True)
    jobs = []
    for rnd in rounds:
        tag = f"r{rnd}"
        wait_sf(tag)
        tg = targets_for(tag, rnd)
        for method, backend, _ in ARMS:
            jobs.append((tag, rnd, method, backend, wmap[backend], tg))
    log(f"启动 {len(jobs)} 条臂腿: {[(j[0], j[2]) for j in jobs]}")
    ok_all = True
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {ex.submit(run_arm, *j): (j[0], j[2]) for j in jobs}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                ok = fut.result()
            except Exception as e:
                log(f"{key} exc: {e}")
                ok = False
            log(f"ARM {key} -> {'DONE' if ok else 'FAILED'}")
            ok_all = ok_all and ok
    log("覆盖率重放...")
    for j in jobs:
        tag, rnd, method, backend, workers, tg = j
        try:
            measure(tag, rnd, method)
        except Exception as e:
            log(f"measure {tag}/{method} exc: {e}")
    log("ROUNDS_ALL_DONE")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
