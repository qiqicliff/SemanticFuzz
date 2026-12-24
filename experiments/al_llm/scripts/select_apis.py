#!/usr/bin/env python
"""al_llm 消融：从高质量 API 池中抽取 3 轮 × 10 个 PyTorch API（互不重复）。

数据源（复用 ablfull/llm_seedmut 已审计的高质量池）：
  /home/zhourongkui/work/2026/SF/sf3/r2/work/ablfull/llm_seedmut/samples/pool_pytorch.json
  (eligible = 977 个满足 help 200-12000 字符 + extract 语义完整 + 非毒化/非联网)
排除：
  - 旧小规模消融已测 API（ledger.json tested，162 个）
  - 新实验自身已选轮次
抽样：按模块前缀（前两段）分层贪心均衡，固定随机种子 20261223。
"""
import argparse, json, os, random, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIOR = "/home/zhourongkui/work/2026/SF/sf3/r2/work/ablfull/llm_seedmut/samples"


def load_json(p, d=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def save_json(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def stratum(a):
    p = str(a).split(".")
    return ".".join(p[:2]) if len(p) >= 2 else p[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--lib", default="pytorch")
    args = ap.parse_args()

    pool = load_json(os.path.join(PRIOR, f"pool_{args.lib}.json"), {})
    eligible = list(pool.get("eligible") or [])
    prior = load_json(os.path.join(PRIOR, "ledger.json"), {}) or {}
    prior_tested = set(((prior.get("libs") or {}).get(args.lib) or {}).get("tested") or [])
    # 也排除旧实验三轮列出的全部 API
    for v in (((prior.get("libs") or {}).get(args.lib) or {}).get("rounds") or {}).values():
        prior_tested.update(v or [])

    sdir = os.path.join(ROOT, "samples", args.lib)
    os.makedirs(sdir, exist_ok=True)
    led_p = os.path.join(ROOT, "samples", "ledger.json")
    led = load_json(led_p, {"libs": {}}) or {"libs": {}}
    lrec = led["libs"].setdefault(args.lib, {"rounds": {}, "tested": sorted(prior_tested), "history": []})
    tested = set(lrec.get("tested") or []) | prior_tested

    existing = {}
    for r in range(1, args.rounds + 1):
        p = os.path.join(sdir, f"round{r}.txt")
        if os.path.exists(p):
            apis = [x.strip() for x in open(p, encoding="utf-8") if x.strip()]
            if apis:
                existing[r] = apis
    for r, apis in existing.items():
        tested.update(apis)

    pool_apis = [a for a in eligible if a not in tested]
    rng = random.Random(args.seed)
    rng.shuffle(pool_apis)
    buckets = {r: list(existing.get(r, [])) for r in range(1, args.rounds + 1)}
    cnt = {r: {} for r in range(1, args.rounds + 1)}
    for r in buckets:
        for a in buckets[r]:
            st = stratum(a); cnt[r][st] = cnt[r].get(st, 0) + 1
    for a in pool_apis:
        open_r = [r for r in range(1, args.rounds + 1) if len(buckets[r]) < args.n]
        if not open_r:
            break
        st = stratum(a)
        open_r.sort(key=lambda r: (cnt[r].get(st, 0), len(buckets[r]), r))
        r = open_r[0]
        buckets[r].append(a); cnt[r][st] = cnt[r].get(st, 0) + 1
    for r in range(1, args.rounds + 1):
        if len(buckets[r]) < args.n:
            raise SystemExit(f"候选不足: round{r}={len(buckets[r])}/{args.n}")
        apis = sorted(buckets[r])
        with open(os.path.join(sdir, f"round{r}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(apis) + "\n")
        save_json(os.path.join(sdir, f"round{r}.json"), {
            "lib": args.lib, "round": r, "n": len(apis), "apis": apis,
            "seed": args.seed, "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "strata": {s: sum(1 for x in apis if stratum(x) == s) for s in sorted({stratum(x) for x in apis})},
        })
        lrec["rounds"][str(r)] = apis
        print(f"round{r}: {len(apis)} APIs")
        for a in apis:
            print("  ", a)
    lrec["tested"] = sorted(tested | {a for v in buckets.values() for a in v})
    lrec["history"].append({"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "rounds": list(range(1, args.rounds + 1)),
                            "n": args.n, "seed": args.seed})
    save_json(led_p, led)
    print("pool eligible:", len(eligible), "excluded prior tested:", len(prior_tested))


if __name__ == "__main__":
    main()
