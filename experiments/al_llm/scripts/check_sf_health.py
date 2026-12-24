#!/usr/bin/env python
"""检查 SF 腿逐 API 健康：阶段完成、有效程序数、timeout/runcrash/runerror。
输出 JSON + 打印疑似"超时/无法顺利测试"的 API 列表。"""
import argparse, json, os


def load(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def read_lines(p):
    if not os.path.exists(p):
        return []
    return [x.strip() for x in open(p, encoding="utf-8", errors="replace") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    leg = args.leg
    apis = read_lines(os.path.join(leg, "apis_planned.txt"))
    st = load(os.path.join(leg, "state.json"), {}) or {}
    dm = load(os.path.join(leg, "dir_map.json"), {}) or {}
    fz = os.path.join(leg, "fuzz_results")
    per = {a: {"success": 0, "exception": 0, "timeout": 0, "runcrash": 0,
               "runerror": 0} for a in apis}
    for cat in ("success", "exception", "timeout", "runcrash", "runerror"):
        for line in read_lines(os.path.join(fz, f"{cat}.txt")):
            p = line.split("{")[0].strip().split(os.sep)
            d = ""
            for i, seg in enumerate(p):
                if seg.startswith("mutated_codes_") and i + 1 < len(p):
                    d = p[i + 1]
                    break
            api = dm.get(d)
            if api in per:
                per[api][cat] += 1
    flags = []
    rows = {}
    for a in apis:
        c = per[a]
        stages = (st.get("apis") or {}).get(a) or {}
        bad_stages = [k for k in ("help", "extract", "decompose", "combos",
                                  "partition", "generate", "mutate")
                      if (stages.get(k) or {}).get("status") != "done"]
        valid = c["success"] + c["exception"]
        reasons = []
        if bad_stages:
            reasons.append("stages:" + ",".join(bad_stages))
        if valid == 0:
            reasons.append("no_valid")
        if c["timeout"] > 0:
            reasons.append(f"timeout={c['timeout']}")
        if c["runcrash"] > 0:
            reasons.append(f"runcrash={c['runcrash']}")
        if c["runerror"] > 0:
            reasons.append(f"runerror={c['runerror']}")
        rows[a] = {"valid": valid, **c, "bad_stages": bad_stages,
                   "unusable_reasons": reasons}
        if reasons:
            flags.append(a)
    out = {"leg": leg, "apis": rows, "flagged": flags}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    for a in apis:
        r = rows[a]
        print(f"{a:60s} valid={r['valid']:3d} ok={r['success']:3d} "
              f"exc={r['exception']:3d} to={r['timeout']} crash={r['runcrash']} "
              f"err={r['runerror']} {'FLAG:' + ','.join(r['unusable_reasons']) if r['unusable_reasons'] else ''}")
    print("flagged:", flags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
