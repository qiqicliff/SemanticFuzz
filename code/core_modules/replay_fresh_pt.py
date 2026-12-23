"""SF fresh 覆盖率重放 v5-PT（PyTorch 版，与 TF 版同构）。

与 TF 版 replay_fresh3.py 的差异：
  1) venv：torch240（torch 2.4.0+cu121, py3.9, coverage 7.10.7）
  2) 覆盖率 source：site-packages/torch（语句分母 ~274,742）
  3) 语料：sf/pytorch/mutated_codes_pytorch（每 <api>__cN 目录 1 个 0_seed + 变体）
  4) NWORK=12（torch 进程内存占用远低于 tensorflow）
  5) 第 1 轮基线：sf/pytorch/coverage（85,423/274,742 = 31.09%）
  6) Mirror PT 基线：81,154/274,742 = 29.54%
其余机制（逐案隔离、逐案归因、12 分钟强杀、HANG_RETRY=5 毒案跳过、
skipped.txt 作为合法输入、分片增量保存、done.txt 单调并集）完全一致。
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

SP = "/path/to/work/2025/DLF/cov0717/torch240/.venv/lib/python3.9/site-packages"
SP_TORCH = SP + "/torch"
PY = "/path/to/work/2025/DLF/cov0717/torch240/.venv/bin/python"
OUT = "/path/to/work/2026/SF/r2/work/full/sf2/pytorch"
ST = os.path.join(OUT, "fresh_pt_state")
LEG_COV = "/path/to/work/2026/SF/r2/work/full/sf/pytorch/coverage/.coverage"
NWORK = 12
CASE_TIMEOUT = 100
HANG_CAP = 160
HANG_RETRY = 5

os.makedirs(ST, exist_ok=True)
# 重置污染计数（done.txt / skipped.txt / 分片均保留；skipped.txt 为合法输入）
_p = os.path.join(ST, "hang.txt")
if os.path.exists(_p):
    os.remove(_p)
for f in os.listdir(ST):
    if f.startswith("hc_") or f.startswith(".cur_"):
        try:
            os.remove(os.path.join(ST, f))
        except OSError:
            pass

LOG = os.path.join(OUT, "replay_fresh_pt.log")


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    fh = open(LOG, "a", encoding="utf-8")
    fh.write(line + "\n")
    fh.close()


_API_RE = re.compile(r"\b(?:torch|nn|F)\s*\.")
_AUTO_IMPORTS = (
    ("torch", "torch", re.compile(r"\btorch\s*\.")),
)


def ensure_imports(code):
    for mod, alias, pat in _AUTO_IMPORTS:
        if not pat.search(code):
            continue
        if re.search(r"^\s*(?:import|from)\s+" + mod + r"\b", code, re.M):
            continue
        code = "import %s\n" % mod
    return code


def api_list():
    root = os.path.join(OUT, "mutated")
    apis = []
    for api in sorted(os.listdir(root)):
        d = os.path.join(root, api)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "0_seed.py")):
            apis.append((api, d))
    return apis


def cases_of(d):
    # 预算口径：0_seed + 前 2 个变体（与 TF 3-case/API 预算一致）
    fns = sorted(f for f in os.listdir(d)
                 if f.endswith(".py") and not f.startswith("__fused__"))
    if "0_seed.py" in fns:
        pick = ["0_seed.py"] + [f for f in fns if f != "0_seed.py"][:2]
    else:
        pick = fns[:3]
    return [os.path.join(d, f) for f in pick]


def load_set(name):
    p = os.path.join(ST, name)
    if not os.path.exists(p):
        return set()
    return set(l.strip() for l in open(p, errors="ignore") if l.strip())


def append_set(name, key):
    with open(os.path.join(ST, name), "a", encoding="utf-8") as f:
        f.write(key + "\n")


def read_cur(wid):
    p = os.path.join(ST, ".cur_w%d" % wid)
    if os.path.exists(p):
        try:
            return open(p).read().strip()
        except OSError:
            return ""
    return ""


# ---------------------------------------------------------------------------
def worker(wid, chunk_file):
    chunk = json.load(open(chunk_file))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def _on_alarm(signum, frame):
        raise TimeoutError("case timeout")
    signal.signal(signal.SIGALRM, _on_alarm)

    import coverage
    df = os.path.join(ST, ".cov_w%d" % wid)
    cov = coverage.Coverage(data_file=df, source=[SP_TORCH], config_file=False)
    if os.path.exists(df):
        try:
            cov.load()
        except Exception:
            pass
    cov.start()
    import torch  # noqa: F401
    log("worker %d 就绪 torch=%s" % (wid, torch.__version__))
    last_case_t = [time.time()]
    cur_api = ["?"]

    def watchdog():
        while True:
            time.sleep(5)
            if time.time() - last_case_t[0] > HANG_CAP:
                log("worker %d 看门狗(卡 %s) → os._exit(99)" % (wid, cur_api[0]))
                os._exit(99)

    threading.Thread(target=watchdog, daemon=True).start()

    for api, d in chunk:
        cur_api[0] = api
        with open(os.path.join(ST, ".cur_w%d" % wid), "w") as f:
            f.write(api)
        for cf in cases_of(d):
            last_case_t[0] = time.time()
            try:
                code = ensure_imports(open(cf, encoding="utf-8",
                                           errors="replace").read())
                ns = {"__name__": "__fused_case__"}
                signal.alarm(CASE_TIMEOUT)
                try:
                    exec(compile(code, cf, "exec"), ns)
                finally:
                    signal.alarm(0)
            except BaseException:
                pass
            last_case_t[0] = time.time()
            try:
                cov.save()
            except Exception:
                pass
        append_set("done.txt", api)
        log("worker %d: %s 完成（累计 %d）" % (wid, api, len(load_set("done.txt"))))
    try:
        os.remove(os.path.join(ST, ".cur_w%d" % wid))
    except OSError:
        pass
    try:
        cov.stop()
        cov.save()
    except Exception as e:
        log("worker %d 收尾异常 %s" % (wid, e))
    log("worker %d 全部完成 %d API" % (wid, len(chunk)))


# ---------------------------------------------------------------------------
def run():
    apis = api_list()
    log("=== fresh PT 启动: %d API 单元 ===" % len(apis))
    n_case = sum(len(cases_of(d)) for _, d in apis)
    log("总 case 数 %d" % n_case)
    t0 = time.time()
    pending = [(a, d) for a, d in apis
               if a not in load_set("done.txt") and a not in load_set("skipped.txt")]
    log("待跑 %d（已完成 %d）" % (len(pending), len(load_set("done.txt"))))
    rounds = 0
    while pending:
        rounds += 1
        k = min(NWORK, len(pending))
        order = sorted(pending, key=lambda x: (len(cases_of(x[1])), x[0]))
        work = [order[i::k] for i in range(k)]
        procs = []
        for i in range(k):
            if not work[i]:
                continue
            tf = os.path.join(ST, ".task_w%d.json" % i)
            json.dump(work[i], open(tf, "w"))
            p = subprocess.Popen([PY, os.path.abspath(__file__), "-w",
                                  str(i), tf],
                                 env=dict(os.environ))
            procs.append((i, p, [a for a, _ in work[i]]))
        log("round %d: %d worker / %d API" % (rounds, len(procs),
                                              sum(len(x[2]) for x in procs)))
        deaths = []
        alive_set = list(procs)
        cur_since = {}
        while alive_set:
            time.sleep(45)
            now = time.time()
            still = []
            for (i, p, myapis) in alive_set:
                rc = p.poll()
                if rc is None:
                    cur = read_cur(i)
                    if i in cur_since:
                        prev_api, t0c = cur_since[i]
                        if prev_api != cur:
                            cur_since[i] = (cur, now)
                        elif now - t0c > 720:
                            log("worker %d 卡在 %s 超 12 分钟 → 强杀(SIGKILL)"
                                % (i, cur))
                            try:
                                os.kill(p.pid, 9)
                            except OSError:
                                pass
                        still.append((i, p, myapis))
                    else:
                        cur_since[i] = (cur, now)
                        still.append((i, p, myapis))
                    continue
                cur = read_cur(i)
                cur_api = cur if cur and cur in myapis else None
                undone = [a for a in myapis if a not in load_set("done.txt")]
                log("worker %d rc=%s，归因API=%s，未完成 %d → 重派"
                    % (i, rc, cur_api, len(undone)))
                deaths.append((i, rc, myapis, undone, cur_api))
            alive_set = still
        blame = []
        for i, rc, myapis, undone, cur_api in deaths:
            if cur_api and rc not in (0,):
                blame.append(cur_api)
        for a in blame:
            append_set("hang.txt", a)
        done_now = load_set("done.txt")
        skip_now = load_set("skipped.txt")
        pending = [(a, d) for a, d in pending if a not in done_now and a not in skip_now]
        hang = sorted(load_set("hang.txt"))
        for h in hang:
            if h in load_set("skipped.txt"):
                continue
            c = os.path.join(ST, "hc_" + h.replace(".", "_").replace("/", "_"))
            n = 0
            if os.path.exists(c):
                txt = open(c).read().strip()
                n = int(txt) if txt.isdigit() else 0
            if n >= HANG_RETRY:
                append_set("skipped.txt", h)
                log("跳过毒案 %s（归因 %d 次）" % (h, n))
            else:
                with open(c, "a") as f:
                    f.write("1\n")
        pending = [(a, d) for a, d in pending if a not in load_set("skipped.txt")]
        if rounds > 60:
            log("round 上限，剩余 %d" % len(pending))
            break
    # ---------------- 归并 ----------------
    import coverage
    fresh_dir = os.path.join(OUT, "cov_fresh")
    os.makedirs(fresh_dir, exist_ok=True)
    comb = os.path.join(fresh_dir, ".coverage")
    for old in (comb, os.path.join(fresh_dir, "coverage.json")):
        if os.path.exists(old):
            os.remove(old)
    shards = sorted(os.path.join(ST, f) for f in os.listdir(ST)
                    if f.startswith(".cov_w"))
    log("分片 %d 个，归并 fresh" % len(shards))
    cov = coverage.Coverage(data_file=comb, config_file=False)
    cov.combine(data_paths=shards, strict=False)
    cov.save()
    c2 = coverage.Coverage(data_file=comb, source=[SP_TORCH], config_file=False)
    c2.load()
    js = os.path.join(fresh_dir, "coverage.json")
    c2.json_report(outfile=js)
    d = json.load(open(js))
    t = d["totals"]
    fresh = {"covered_lines": t["covered_lines"],
             "num_statements": t["num_statements"],
             "percent": round(t["percent_covered"], 4),
             "files": len(d["files"])}
    log("FRESH_PT: %s" % fresh)
    udir = os.path.join(OUT, "cov_union")
    os.makedirs(udir, exist_ok=True)
    ucomb = os.path.join(udir, ".coverage")
    if os.path.exists(ucomb):
        os.remove(ucomb)
    covu = coverage.Coverage(data_file=ucomb, config_file=False)
    covu.combine(data_paths=[LEG_COV, comb], strict=False)
    covu.save()
    c3 = coverage.Coverage(data_file=ucomb, source=[SP_TORCH], config_file=False)
    c3.load()
    ujs = os.path.join(udir, "coverage.json")
    c3.json_report(outfile=ujs)
    du = json.load(open(ujs))
    tu = du["totals"]
    union = {"covered_lines": tu["covered_lines"],
             "num_statements": tu["num_statements"],
             "percent": round(tu["percent_covered"], 4)}
    log("UNION_PT(第1轮∪fresh): %s" % union)
    out = {"fresh": fresh, "union": union, "wall_s": round(time.time() - t0),
           "mirror_pt": {"covered_lines": 81154, "num_statements": 274742,
                          "percent": 29.54, "programs": 1525,
                          "gen_s": 7502.3, "cov_s": 70.4},
           "sf_round1_pt": {"covered_lines": 85423, "num_statements": 274742,
                             "percent": 31.09}}
    json.dump(out, open(os.path.join(OUT, "fresh_pt_final.json"), "w"),
              indent=2)
    log("REPLAY_FRESH_PT_DONE")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "-w":
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        run()
