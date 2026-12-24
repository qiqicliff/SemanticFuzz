#!/usr/bin/env python
"""GLM-5.3-flash 补跑：按更新后的 claude.md（Responses API, stream=true）。
先探活（每 15s 重试，最长 20 分钟）；一旦可用，按与其他臂完全相同口径跑
al-glm（模板提示词 + 长度约束 + 同有效程序数 232），随后重放覆盖率并汇总。
"""
import json, os, shutil, subprocess, sys, time, urllib.request, urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = "/home/zhourongkui/work/2026/SF/sf3/r2"
ORCH = "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python"
WORK = os.path.join(ROOT, "work")
LOGS = os.path.join(ROOT, "runlogs")
APIS = os.path.join(ROOT, "samples", "pytorch", "round1.txt")
TARGETS = os.path.join(ROOT, "samples", "pytorch", "round1.targets.json")
SF_LEG = os.path.join(WORK, "r1", "sf", "pytorch")
GLM_LEG = os.path.join(WORK, "r1", "al-glm", "pytorch")
GLM_URL = "https://share-codex.top/v1/responses"
GLM_KEY = "sk-9ee5958f9372257587df714f04fa1eb8f14c5e0227bc89fe8cbac5aea555e097"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def sh(cmd, env=None, logf=None, timeout=6 * 3600):
    if logf:
        with open(logf, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            lf.flush()
            p = subprocess.Popen(cmd, env=env, stdout=lf,
                                 stderr=subprocess.STDOUT, cwd=R2,
                                 start_new_session=True)
            t0 = time.time()
            while p.poll() is None:
                if time.time() - t0 > timeout:
                    try: os.killpg(os.getpgid(p.pid), 9)
                    except Exception: pass
                    return -9
                time.sleep(10)
            return p.returncode
    r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                       cwd=R2, timeout=timeout)
    return r.returncode


def probe():
    body = {"model": "glm-5.3-flash", "input": "请只输出: x = 1 + 1",
            "max_output_tokens": 32, "stream": True, "reasoning": {"effort": "none"}}
    req = urllib.request.Request(
        GLM_URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + GLM_KEY,
                 "Accept": "text/event-stream",
                 "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            head = resp.read(400).decode("utf-8", "replace")
            return True, f"http {resp.status} {head[:120]}"
    except urllib.error.HTTPError as e:
        body = ""
        try: body = e.read().decode("utf-8", "replace")[:200]
        except Exception: pass
        # 400 可能只是 reasoning 字段不被接受
        if e.code == 400 and ("reasoning" in body.lower() or "unsupported" in body.lower()):
            body2 = {"model": "glm-5.3-flash", "input": "请只输出: x = 1 + 1",
                     "max_output_tokens": 32, "stream": True}
            req2 = urllib.request.Request(
                GLM_URL, data=json.dumps(body2).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + GLM_KEY,
                         "Accept": "text/event-stream",
                         "User-Agent": UA})
            try:
                with urllib.request.urlopen(req2, timeout=30) as resp2:
                    head = resp2.read(400).decode("utf-8", "replace")
                    return True, f"http {resp2.status} (no reasoning) {head[:120]}"
            except urllib.error.HTTPError as e2:
                try: return False, f"{e2.code} {(e2.read().decode() or '')[:150]}"
                except Exception: return False, f"{e2.code}"
        return False, f"{e.code} {body[:150]}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def run_arm():
    if os.path.isdir(GLM_LEG):
        shutil.rmtree(GLM_LEG)
    r = subprocess.run(
        [ORCH, os.path.join(ROOT, "scripts", "prepop_from_sf.py"),
         "--src", SF_LEG, "--dst", GLM_LEG, "--method", "al-glm",
         "--lib", "pytorch"], capture_output=True, text=True)
    log(f"prepop rc={r.returncode} {r.stdout.strip()} {r.stderr[:200]}")
    if r.returncode != 0:
        return False
    cmd = [ORCH, os.path.join(R2, "r2.py"), "run",
           "--method", "al-glm", "--lib", "pytorch",
           "--work", WORK, "--tag", "r1", "--apis-file", APIS]
    for s in ["sf_mut_workers=2", "sf_batch_dirs=2", "sf_func2=0",
              "sf_mirror_mutate=0", "sf_ctx_mutate=0", "sf_ast=0",
              "sf_param_cap=16", "sf_api_timeout_s=420",
              "mem_floor_mb=16000", "child_as_gb=16",
              "sf_fuzz_timeout_s=60", "sf_stall_timeout_s=1800",
              "sf_llm_workers=3"]:
        cmd += ["--set", s]
    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "LLM_ABL_BACKEND": "alglm",
        "SF_LLM_MATCH_VARIANTS": "1",
        "SF_LLM_TEMPERATURE": "0.7",
        "SF_LLM_SEED_MUTATE": "0",
        "SF_LLM_TARGETS_FILE": TARGETS,
        "SF_LLM_TEMPLATE_PROMPT": "1",
        "SF_LLM_KEEP_PROMPTS": "1",
        "SF_LLM_MAX_TOPPUP": "4",
    })
    rc = sh(cmd, env=env, logf=os.path.join(LOGS, "al-glm_r1.log"))
    log(f"al-glm r2 rc={rc}")
    op = os.path.join(ROOT, "results", "al-glm_cov.json")
    rc2 = sh([ORCH, os.path.join(ROOT, "scripts", "measure_legs_cov.py"),
              "--legs", GLM_LEG, "--lib", "pytorch", "--out", op,
              "--workers", "6", "--timeout", "180"],
             env=dict(os.environ), logf=os.path.join(LOGS, "al-glm_cov.log"))
    log(f"al-glm coverage replay rc={rc2} -> {op}")
    return rc == 0 and rc2 == 0


def main():
    os.makedirs(LOGS, exist_ok=True)
    wait_s = int(sys.argv[1]) if len(sys.argv) > 1 else 20 * 60
    t0 = time.time()
    while time.time() - t0 < wait_s:
        ok, info = probe()
        log(f"[glm-probe] ok={ok} {info}")
        if ok:
            log("GLM 网关恢复，开始补跑 al-glm")
            ok2 = run_arm()
            log(f"al-glm 补跑结束 ok={ok2}")
            try:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts",
                                "collect_pilot.py")], check=False)
            except Exception as e:
                log(f"collect 失败: {e}")
            return 0 if ok2 else 1
        time.sleep(15)
    log(f"GLM 网关在 {wait_s}s 内仍未恢复，放弃本次补跑")
    return 2


if __name__ == "__main__":
    sys.exit(main())
