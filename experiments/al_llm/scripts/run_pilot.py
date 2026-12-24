#!/usr/bin/env python
"""al_llm 消融 pilot（一轮 10 API，PyTorch）：
  1) 等待 SF 腿完成（Qwen80b 后端；功能变异优先，参数变异少量）
  2) 从 SF 腿提取 targets（每 API 有效程序数 + 中位行数）
  3) 运行纯 LLM 臂（dsv4 / glm-5.3-flash / gpt-6-sol）：
     提示词仅 = SF 相同语义模板信息 + 一句生成调用该 API 代码的提示词；
     行数限制与 SF 中位行数 ±20% 对齐；每 API 有效程序数与 SF 相同
  4) 各臂独立重放测量覆盖率（measure_legs_cov.py）
GLM 网关 share-codex.top 若 502 不可用：先跑 dsv4/gpt，后台轮询网关恢复后再跑 GLM。
"""
import json, os, subprocess, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = "/home/zhourongkui/work/2026/SF/sf3/r2"
ORCH = "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python"
WORK = os.path.join(ROOT, "work")
LOGS = os.path.join(ROOT, "runlogs")
SAMPLES = os.path.join(ROOT, "samples", "pytorch")
TARGETS = os.path.join(SAMPLES, "round1.targets.json")
APIS = os.path.join(SAMPLES, "round1.txt")

LLM_SET_COMMON = [
    "sf_mut_workers=2", "sf_batch_dirs=2", "sf_func2=0",
    "sf_mirror_mutate=0", "sf_ctx_mutate=0", "sf_ast=0",
    "sf_param_cap=16", "sf_api_timeout_s=420",
    "mem_floor_mb=16000", "child_as_gb=16",
    "sf_fuzz_timeout_s=60", "sf_stall_timeout_s=1800",
]
ARMS = [("al-dsv4", "dsv4", 6), ("al-gpt", "gpt", 4), ("al-glm", "alglm", 2)]
GLM_KEY = "sk-9ee5958f9372257587df714f04fa1eb8f14c5e0227bc89fe8cbac5aea555e097"
GLM_URL = "https://share-codex.top/v1/chat/completions"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

_LOCK = threading.Lock()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(m):
    with _LOCK:
        print(f"[{now()}] {m}", flush=True)


def leg_dir(method, tag="r1"):
    return os.path.join(WORK, tag, method, "pytorch")


def load_json(p, d=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def leg_done(leg):
    r = load_json(os.path.join(leg, "result.json"), {}) or {}
    return r.get("status") == "completed"


def wait_sf():
    leg = leg_dir("sf")
    log(f"等待 SF 腿完成: {leg}")
    t0 = time.time()
    last = None
    while not leg_done(leg):
        if time.time() - t0 > 4 * 3600:
            raise SystemExit("[pilot] SF 腿等待超时")
        d = load_json(os.path.join(leg, "progress.json"), {}) or {}
        line = (f"SF phase={d.get('phase')} globals={d.get('globals')} "
                f"updated={d.get('updated_at')}")
        if line != last:
            log(line)
            last = line
        time.sleep(10)
    r = load_json(os.path.join(leg, "result.json"), {})
    log(f"SF 完成: status={r.get('status')} programs={r.get('programs')} "
        f"coverage={r.get('coverage')} seconds={r.get('seconds')} "
        f"tokens={(r.get('tokens') or {}).get('total')}")


def run_targets():
    if not os.path.exists(TARGETS):
        r = subprocess.run(
            [ORCH, os.path.join(ROOT, "scripts", "extract_targets.py"),
             "--sf-leg", leg_dir("sf"), "--out", TARGETS,
             "--max-files-per-api", "16"],
            capture_output=True, text=True)
        log(f"extract_targets rc={r.returncode}: {r.stdout.strip()} "
            f"{r.stderr.strip()[:300]}")
        if r.returncode != 0:
            raise SystemExit("targets 抽取失败")
    t = load_json(TARGETS, {})
    log(f"targets: {len(t)} APIs, 总有效程序="
        f"{sum(int(v.get('n', 0)) for v in t.values())}")
    return t


def probe_glm():
    body = {"model": "glm-5.3-flash", "max_tokens": 32,
            "messages": [{"role": "user", "content": "请只输出: x = 1 + 1"}]}
    req = urllib.request.Request(GLM_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + GLM_KEY,
                                          "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            d = json.load(resp)
            txt = ((d.get("choices") or [{}])[0].get("message") or {}).get(
                "content") or ""
            return bool(txt.strip()), f"http {resp.status}"
    except Exception as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:120]
        except Exception:
            pass
        return False, f"{type(e).__name__}: {e} {body}"


def run_arm(method, backend, workers):
    leg = leg_dir(method)
    if leg_done(leg):
        log(f"{method} 已完成，跳过")
        return True
    r = subprocess.run(
        [ORCH, os.path.join(ROOT, "scripts", "prepop_from_sf.py"),
         "--src", leg_dir("sf"), "--dst", leg,
         "--method", method, "--lib", "pytorch"],
        capture_output=True, text=True)
    if r.returncode != 0:
        log(f"{method} prepop 失败: {r.stdout} {r.stderr[:300]}")
        return False
    cmd = [ORCH, os.path.join(R2, "r2.py"), "run",
           "--method", method, "--lib", "pytorch",
           "--work", WORK, "--tag", "r1", "--apis-file", APIS]
    for s in LLM_SET_COMMON + [f"sf_llm_workers={workers}"]:
        cmd += ["--set", s]
    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "LLM_ABL_BACKEND": backend,
        "SF_LLM_MATCH_VARIANTS": "1",
        "SF_LLM_TEMPERATURE": "0.7",
        "SF_LLM_SEED_MUTATE": "0",
        "SF_LLM_TARGETS_FILE": TARGETS,
        "SF_LLM_TEMPLATE_PROMPT": "1",
        "SF_LLM_KEEP_PROMPTS": "1",
        "SF_LLM_MAX_TOPPUP": "4",
    })
    logf = os.path.join(LOGS, f"{method}_r1.log")
    log(f"启动 {method} (backend={backend}, workers={workers}) -> {logf}")
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== [{now()}] {method} run =====\n")
        lf.flush()
        p = subprocess.Popen(cmd, env=env, stdout=lf,
                             stderr=subprocess.STDOUT, cwd=R2,
                             start_new_session=True)
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > 8 * 3600:
                import signal
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass
                log(f"{method} 超时")
                return False
            time.sleep(10)
        rc = p.returncode
    ok = leg_done(leg)
    r = load_json(os.path.join(leg, "result.json"), {}) or {}
    log(f"{method} 结束 rc={rc} ok={ok} programs={r.get('programs')} "
        f"cov={(r.get('coverage') or {}).get('percent')} "
        f"tokens={(r.get('tokens') or {}).get('total')} "
        f"seconds={r.get('seconds')}")
    return ok


def run_cov():
    out = {}
    legs = [("sf", leg_dir("sf"))] + [(m, leg_dir(m)) for m, _, _ in ARMS]
    for name, leg in legs:
        if not os.path.isdir(leg):
            continue
        op = os.path.join(ROOT, "results", f"{name}_cov.json")
        if os.path.exists(op):
            out[name] = load_json(op, {})
            log(f"覆盖率已存在: {name} {out[name].get('percent')}%")
            continue
        r = subprocess.run(
            [ORCH, os.path.join(ROOT, "scripts", "measure_legs_cov.py"),
             "--legs", leg, "--lib", "pytorch", "--out", op,
             "--workers", "6", "--timeout", "180"],
            capture_output=True, text=True)
        log(f"覆盖率重放 {name} rc={r.returncode}: {r.stdout.strip()[-200:]} "
            f"{r.stderr.strip()[-200:]}")
        if os.path.exists(op):
            out[name] = load_json(op, {})
    return out


def glm_retry_loop(stop_evt, result):
    """GLM 网关 502 时后台轮询；恢复后启动 al-glm。"""
    t0 = time.time()
    while not stop_evt.is_set() and time.time() - t0 < 25 * 60:
        ok, info = probe_glm()
        log(f"[glm-probe] {info}")
        if ok:
            result["glm"] = run_arm("al-glm", "alglm", 2)
            return
        time.sleep(60)
    result["glm"] = False
    log("GLM 网关 25 分钟内未恢复，跳过 al-glm")


def main():
    os.makedirs(LOGS, exist_ok=True)
    wait_sf()
    run_targets()

    glm_ok, glm_info = probe_glm()
    log(f"GLM 网关探活: ok={glm_ok} {glm_info}")
    glm_result = {"glm": None}
    glm_stop = threading.Event()
    glm_thread = None
    if glm_ok:
        arms_now = ARMS
    else:
        arms_now = [a for a in ARMS if a[0] != "al-glm"]
        glm_thread = threading.Thread(target=glm_retry_loop,
                                      args=(glm_stop, glm_result), daemon=True)
        glm_thread.start()

    with ThreadPoolExecutor(max_workers=len(arms_now)) as ex:
        futs = {ex.submit(run_arm, m, b, w): m for m, b, w in arms_now}
        for fut in as_completed(futs):
            m = futs[fut]
            try:
                ok = fut.result()
            except Exception as e:
                log(f"{m} 异常: {e}")
                ok = False
            log(f"ARM {m} -> {'DONE' if ok else 'FAILED'}")

    if glm_thread is not None:
        glm_thread.join(timeout=300)
        glm_stop.set()
        log(f"GLM 结果: {glm_result.get('glm')}")
    log("全部 LLM 臂结束，开始覆盖率重放")
    cov = run_cov()
    log(f"覆盖率: {json.dumps(cov, ensure_ascii=False)}")
    log("PILOT_ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
