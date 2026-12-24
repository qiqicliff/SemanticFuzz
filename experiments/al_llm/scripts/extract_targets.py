#!/usr/bin/env python
"""从 SF 腿抽取每 API 的目标：有效程序数 + 程序长度（中位行数/字符数）。

新实验（2026-11-20 用户裁定）：直接 LLM 臂的程序长度必须与 SF 对应 API
的程序长度相当（SF 中位行数 ±20%），因此 targets 同时记录 n 与 lines。

输出格式：
  {"<api>": {"n": <有效程序数>, "lines": <中位行数>, "chars": <中位字符数>}}

有效 = success + exception（能跑完不崩）；长度取该 API 全部落盘变体 .py
（不含 __fused__.py）的中位数。

用法：
  python extract_targets.py --sf-leg <sf_leg_dir> --out <targets.json>
"""
import argparse
import json
import os
import statistics
import sys


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [l.strip() for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf-leg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-cats", default="success,exception")
    ap.add_argument("--max-files-per-api", type=int, default=8,
                    help="每 API 最多采样多少变体文件算长度中位数（I/O 受限时提速）")
    args = ap.parse_args()
    valid_cats = set(x.strip() for x in args.valid_cats.split(","))

    dir_map = load_json(os.path.join(args.sf_leg, "dir_map.json"), None) or {}
    fz = os.path.join(args.sf_leg, "fuzz_results")
    counts = {}
    for cat in valid_cats:
        for line in read_lines(os.path.join(fz, f"{cat}.txt")):
            p = line.split("{")[0].strip().split(os.sep)
            d = ""
            for i, seg in enumerate(p):
                if seg.startswith("mutated_codes_") and i + 1 < len(p):
                    d = p[i + 1]
                    break
            api = dir_map.get(d)
            if api:
                counts[api] = counts.get(api, 0) + 1

    # 程序长度：按 API 统计其所有变体 .py 的行数/字符数中位数
    mut = None
    for name in os.listdir(args.sf_leg):
        if name.startswith("mutated_codes_"):
            mut = os.path.join(args.sf_leg, name)
            break
    lengths = {}
    if mut and os.path.isdir(mut):
        for d in os.listdir(mut):
            api = dir_map.get(d)
            if not api:
                continue
            p = os.path.join(mut, d)
            if not os.path.isdir(p):
                continue
            files = sorted(f for f in os.listdir(p)
                           if f.endswith(".py") and f != "__fused__.py")
            k = args.max_files_per_api
            if k and len(files) > k:
                if k == 1:
                    pick = [0]
                else:
                    pick = sorted({round(i * (len(files) - 1) / (k - 1))
                                   for i in range(k)})
                files = [files[i] for i in pick]
            for fn in files:
                try:
                    s = open(os.path.join(p, fn), encoding="utf-8",
                             errors="replace").read()
                except Exception:
                    continue
                lines = len(s.strip().splitlines()) if s.strip() else 0
                lengths.setdefault(api, []).append((lines, len(s)))

    out = {}
    for api, n in counts.items():
        v = lengths.get(api) or []
        lines = int(statistics.median([x[0] for x in v])) if v else None
        chars = int(statistics.median([x[1] for x in v])) if v else None
        out[api] = {"n": int(n), "lines": lines, "chars": chars}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    ns = sorted(x["n"] for x in out.values())
    ls = sorted(x["lines"] for x in out.values() if x["lines"])
    print(f"[targets] {len(out)} 个 API，有效程序 {sum(ns)}，"
          f"n(min/med/max)={ns[0]}/{ns[len(ns)//2]}/{ns[-1]}")
    if ls:
        print(f"[targets] 长度(行) min/med/max={ls[0]}/{ls[len(ls)//2]}/{ls[-1]}")
    print(f"[targets] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
