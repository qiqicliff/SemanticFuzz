"""
Aggregate the per-API combination statistics into distribution summaries.

Reads {lib}_combos.jsonl for both libraries, computes full_count / valid_count /
validity_ratio distributions (min/median/mean/max, percentiles, histogram
buckets), and writes analysis.json.
"""

import json
import logging
import math
import os
import statistics

from . import config

log = logging.getLogger("unit.analyze")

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


def _load_combos(lib: str):
    path = config.lib_files(lib)["combos"]
    records = {}
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                records[d["api_name"]] = d  # last-wins (dedup by api_name)
            except json.JSONDecodeError:
                pass
    return list(records.values())


def _lib_summary(lib: str, records):
    full = [r["full_count"] for r in records]
    valid = [r["valid_count"] for r in records]
    ratio = [r["validity_ratio"] for r in records if r.get("validity_ratio") is not None]
    exact = sum(1 for r in records if r.get("exact"))
    pruned_apis = sum(1 for r in records if r["valid_count"] < r["full_count"])

    # aggregate prune reasons across APIs
    reasons = {}
    for r in records:
        for k, v in (r.get("prune_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + v

    return {
        "n_apis": len(records),
        "full_count": _summary(full),   # theoretical |C_full| before type-binding
        "valid_count": _summary(valid),  # exact |U| after same-dtype binding + pruning
        "validity_ratio": _summary(ratio),
        "full_hist": _hist(full),
        "valid_hist": _hist(valid),
        "n_exact": exact,
        "n_apis_pruned": pruned_apis,
        "prune_reasons": reasons,
    }


def analyze():
    out = {}
    for lib in ("pytorch", "tensorflow"):
        recs = _load_combos(lib)
        out[lib] = _lib_summary(lib, recs)
        log.info("[%s] %d API combination records loaded", lib, len(recs))

    # overall (pool both libraries)
    all_recs = _load_combos("pytorch") + _load_combos("tensorflow")
    out["overall"] = _lib_summary("overall", all_recs)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(config.ANALYSIS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log.info("analysis -> %s", config.ANALYSIS_JSON)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    analyze()
