#!/usr/bin/env python
"""按用户要求：随机抽到超时/无法顺利测试的 DL API，直接替换为下一个可用 API。

预筛判据（在 torch240 执行环境内检查）：
  1. 可导入且 callable（排除 module/package 等非调用 API）；
  2. 不依赖不可用后端：排除 torch.mps.* / torch.cuda.* / torch.distributed.* /
     torch.nn.parallel.*（本机仅 CPU，无 MPS/RPC/多卡）；
  3. 候选来自高质量池（pool_pytorch.json eligible）且未被历史/本轮使用。
被替换的 API 与替补记录到 samples/pytorch/replacements.json。
"""
import json, os, random, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "samples")
POOL = "/home/zhourongkui/work/2026/SF/sf3/r2/work/ablfull/llm_seedmut/samples/pool_pytorch.json"
TORCH_PY = "/home/zhourongkui/work/2025/DLF/cov0717/torch240/.venv/bin/python"
BAD_PREFIX = ("torch.mps.", "torch.cuda.", "torch.distributed.",
              "torch.nn.parallel.")


def load(p, d=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def save(p, o):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def precheck(apis):
    """在 torch240 环境批量检查：返回 {api: (ok, reason)}"""
    code = r'''
import json, sys, importlib
apis = json.loads(sys.stdin.read())
out = {}
for a in apis:
    if any(a.startswith(p) for p in ("torch.mps.", "torch.cuda.",
            "torch.distributed.", "torch.nn.parallel.")):
        out[a] = [False, "unavailable_backend_prefix"]
        continue
    try:
        ms = a.split(".")
        m = importlib.import_module(ms[0])
        for p in ms[1:]:
            m = getattr(m, p)
        if not callable(m):
            out[a] = [False, "not_callable:" + type(m).__name__]
        else:
            out[a] = [True, type(m).__name__]
    except Exception as e:
        out[a] = [False, f"import_error:{type(e).__name__}:{str(e)[:80]}"]
print(json.dumps(out))
'''
    r = subprocess.run([TORCH_PY, "-c", code], input=json.dumps(apis),
                       capture_output=True, text=True, timeout=300)
    try:
        raw = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        raise SystemExit(f"precheck 解析失败: {r.stdout[:300]} {r.stderr[:300]}")
    return {a: (bool(v[0]), v[1]) for a, v in raw.items()}


def main():
    pool = load(POOL, {})
    eligible = list(pool.get("eligible") or [])
    led_p = os.path.join(SAMPLES, "ledger.json")
    led = load(led_p, {"libs": {}}) or {"libs": {}}
    lrec = led["libs"].setdefault("pytorch", {"rounds": {}, "tested": [],
                                              "history": []})
    tested = set(lrec.get("tested") or [])
    rdir = os.path.join(SAMPLES, "pytorch")
    rounds = {}
    for r in (2, 3):
        apis = [x.strip() for x in open(os.path.join(rdir, f"round{r}.txt"),
                                        encoding="utf-8") if x.strip()]
        rounds[r] = apis
        tested.update(apis)
    # 候选队列：eligible 中未用过的，按固定种子确定性打乱
    remaining = [a for a in eligible if a not in tested]
    rng = random.Random(20261223)
    rng.shuffle(remaining)

    all_in = sorted({a for v in rounds.values() for a in v})
    chk = precheck(all_in)
    rep_p = os.path.join(rdir, "replacements.json")
    rep = load(rep_p, {"replacements": []}) or {"replacements": []}

    # 先批量预检候选池（直到足够替补），逐个取第一个可用
    queue = list(remaining)
    prefetched = 0
    for r in (2, 3):
        new_apis = []
        for a in rounds[r]:
            ok, reason = chk.get(a, (False, "missing"))
            if ok:
                new_apis.append(a)
                continue
            # 从剩余队列找下一个可用 API
            repl = None
            while queue:
                cand = queue.pop(0)
                if cand in tested:
                    continue
                cok, creason = precheck([cand])[cand]
                if cok:
                    repl = cand
                    chk[cand] = (True, creason)
                    break
                else:
                    rep["replacements"].append({
                        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "round": r, "replaced": None, "skipped_candidate": cand,
                        "reason": creason})
            if repl is None:
                raise SystemExit(f"候选池耗尽，无法替换 {a}")
            tested.add(repl)
            new_apis.append(repl)
            rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "round": r,
                   "replaced": a, "reason": reason, "replacement": repl,
                   "replacement_type": chk[repl][1]}
            rep["replacements"].append(rec)
            print(f"[replace] round{r}: {a} ({reason}) -> {repl}")
        # 保持排序? 保持原顺序位置（替补原地替换）或排序；这里保持位置替换
        rounds[r] = new_apis
        if any(a != b for a, b in zip(new_apis, [x.strip() for x in open(
                os.path.join(rdir, f"round{r}.txt"), encoding="utf-8") if x.strip()])):
            with open(os.path.join(rdir, f"round{r}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(new_apis) + "\n")
            js = load(os.path.join(rdir, f"round{r}.json"), {}) or {}
            js["apis"] = new_apis
            js["n"] = len(new_apis)
            js["replaced_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save(os.path.join(rdir, f"round{r}.json"), js)
        lrec["rounds"][str(r)] = new_apis
    lrec["tested"] = sorted(set(lrec.get("tested") or []) | tested)
    lrec["history"].append({
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "replaced unusable APIs in round2/3",
        "replacements": [x for x in rep["replacements"] if x.get("replaced")]})
    save(led_p, led)
    save(rep_p, rep)
    # 最终复核
    final = {}
    for r in (2, 3):
        final[r] = precheck(rounds[r])
        for a, (ok, why) in final[r].items():
            if not ok:
                raise SystemExit(f"round{r} 仍有不可用 API: {a} {why}")
    print("final round2:", rounds[2])
    print("final round3:", rounds[3])


if __name__ == "__main__":
    main()
