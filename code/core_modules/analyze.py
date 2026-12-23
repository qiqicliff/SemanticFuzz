"""
把逐 API 组合统计聚合为分布摘要（与 evaluate/unit/analyze.py 一致）。

读取两个库的 {lib}_combos.jsonl，计算 full_count / valid_count /
validity_ratio 分布（min/median/mean/max、分位数、直方图桶），写入 analysis.json。
"""

import json
import logging
import math
import os
import statistics

import config

log = logging.getLogger("sf.analyze")

HIST_BUCKETS = [
    (1, 1, "1"),
    (2, 10, "2-10"),
    (11, 100, "11-100"),
    (101, 1_000, "101-1e3"),
    (1_001, 10_000, "1e3-1e4"),
    (10_001, 100_000, "1e4-1e5"),
    (100_001, 1_000_000, "1e5-1e6"),
    (1_000_001, None, ">1e6"),
]


def _percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def _summary(vals):
    if not vals:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None,
                "p90": None, "p95": None, "p99": None}
    return {
        "n": len(vals),
        "min": min(vals),
        "median": statistics.median(vals),
        "mean": round(statistics.mean(vals), 2),
        "max": max(vals),
        "p90": _percentile(vals, 90),
        "p95": _percentile(vals, 95),
        "p99": _percentile(vals, 99),
    }


def _hist(vals):
    hist = {label: 0 for _, _, label in HIST_BUCKETS}
    for v in vals:
        for lo, hi, label in HIST_BUCKETS:
            if (v >= lo) and (hi is None or v <= hi):
                hist[label] += 1
                break
    return hist


def _load_combos(lib: str, combos_path: str = None):
    path = combos_path or config.lib_files(lib)["combos"]
    records = {}
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                records[d["api_name"]] = d  # 后写覆盖（按 api_name 去重）
            except json.JSONDecodeError:
                pass
    return list(records.values())


def _lib_summary(lib: str, records):
    full = [r["full_count"] for r in records]
    valid = [r["valid_count"] for r in records]
    ratio = [r["validity_ratio"] for r in records if r.get("validity_ratio") is not None]
    exact = sum(1 for r in records if r.get("exact"))
    pruned_apis = sum(1 for r in records if r["valid_count"] < r["full_count"])

    # 跨 API 聚合剪枝原因
    reasons = {}
    for r in records:
        for k, v in (r.get("prune_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + v

    return {
        "n_apis": len(records),
        "full_count": _summary(full),    # 类型绑定前的理论 |C_full|
        "valid_count": _summary(valid),  # same-dtype 绑定 + 剪枝后的精确 |U|
        "validity_ratio": _summary(ratio),
        "full_hist": _hist(full),
        "valid_hist": _hist(valid),
        "n_exact": exact,
        "n_apis_pruned": pruned_apis,
        "prune_reasons": reasons,
    }


def analyze(combos_paths: dict = None):
    """
    combos_paths: 可选 {"pytorch": path, "tensorflow": path}，
    缺省使用 config.lib_files 的路径。
    """
    combos_paths = combos_paths or {}
    out = {}
    for lib in ("pytorch", "tensorflow"):
        recs = _load_combos(lib, combos_paths.get(lib))
        out[lib] = _lib_summary(lib, recs)
        log.info("[%s] 加载 %d 条 API 组合记录", lib, len(recs))

    # overall（两库合并）
    all_recs = (_load_combos("pytorch", combos_paths.get("pytorch"))
                + _load_combos("tensorflow", combos_paths.get("tensorflow")))
    out["overall"] = _lib_summary("overall", all_recs)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(config.ANALYSIS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log.info("analysis -> %s", config.ANALYSIS_JSON)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    analyze()
