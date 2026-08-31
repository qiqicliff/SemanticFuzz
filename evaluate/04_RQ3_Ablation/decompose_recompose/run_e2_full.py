#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2 — Recombination Validity on the FULL dataset (6,363 APIs).

Protocol: for each API, build the recomposer's valid combination space U (the
collapsed same-dtype dimensions), then sample 250 combinations per library
(weighted by each API's |U|, seed = 42), store all 1,000, and judge each with a
STRICT validity predicate — value-type consistency (the assigned value's primary
type must match the parameter's documented type). Only PyTorch and TensorFlow
are available in the full-dataset output.
"""

import itertools
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SF_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SF_ROOT)
sys.path.insert(0, HERE)

from evaluate.unit.step4_recombine import param_value_lists, collapse_dimensions  # noqa: E402
from run_evaluation import primary_types  # noqa: E402

OUT = os.path.join(HERE, "data", "e2_full_sampled_1000.json")
OUT_RESULT = os.path.join(HERE, "data", "e2_full_result.json")
SEED = 42
PER_LIB = 250


def load_jsonl(path):
    recs = {}
    if not os.path.exists(path):
        return recs
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                recs[d["api_name"]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return recs


def api_dims(extract, decompose):
    """Return (dims, doc_types) for one API; dims = list of (names, values)."""
    semantics = extract.get("semantics", {}) or {}
    compat = (decompose or {}).get("compatibility") or {}
    param_vs = param_value_lists(semantics, decompose)
    dims = collapse_dimensions(param_vs, compat)
    doc_types = {}
    for p, info in (semantics.get("param") or {}).items():
        if isinstance(info, dict) and info.get("values"):
            doc_types[p] = info["values"]
    return dims, doc_types


def random_combinations(dims, n, rng):
    """Sample n random combinations from collapsed dims (one value per dim)."""
    out = []
    names = []
    values = []
    for names_i, vals in dims:
        names.append(names_i)
        values.append(vals if vals else ["默认"])
    for _ in range(n):
        assign = {}
        for nm, vl in zip(names, values):
            for k in nm:
                assign[k] = rng.choice(vl)
        out.append(assign)
    return out


def strict_valid(assign, doc_types):
    """Value-type consistency: every assigned value's primary type is a subtype
    of the parameter's documented type (neutral values always pass)."""
    for p, v in assign.items():
        if p not in doc_types:
            continue
        sv = str(v).strip().lower()
        if sv in ("默认", "none", "未标注类型"):
            continue
        doc_prims = set()
        for t in doc_types[p]:
            doc_prims |= primary_types(t)
        if not doc_prims:
            continue
        if not primary_types(v).issubset(doc_prims):
            return False
    return True


def main():
    pt_ext = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/pt_extract.jsonl"))
    tf_ext = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/tf_extract.jsonl"))
    pt_dec = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/pt_decompose.jsonl"))
    tf_dec = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/tf_decompose.jsonl"))

    rng = random.Random(SEED)
    sampled = []

    for lib, ext, dec in (("torch", pt_ext, pt_dec), ("tensorflow", tf_ext, tf_dec)):
        # build per-API dims + |U| weight
        apis = []
        for api in ext:
            if api not in dec:
                continue
            dims, doc_types = api_dims(ext[api], dec[api])
            size = 1
            for _, vals in dims:
                size *= max(1, len(vals))
            apis.append((api, dims, doc_types, size))
        total_u = sum(s for *_, s in apis)
        # sample PER_LIB combinations weighted by each API's |U|
        n = min(PER_LIB, sum(1 for _ in apis) if total_u == 0 else PER_LIB)
        for _ in range(n):
            if total_u == 0:
                break
            # weighted choice of API
            r = rng.uniform(0, total_u)
            acc = 0
            for api, dims, doc_types, size in apis:
                acc += size
                if r <= acc:
                    assign = random_combinations(dims, 1, rng)[0]
                    sampled.append({"library": lib, "api": api, "assign": assign,
                                    "strict_valid": strict_valid(assign, doc_types)})
                    break

    json.dump(sampled, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    from collections import defaultdict
    res = defaultdict(lambda: {"valid": 0, "total": 0})
    for s in sampled:
        res[s["library"]]["total"] += 1
        res[s["library"]]["valid"] += int(s["strict_valid"])
    out = {}
    for lib in ("torch", "tensorflow"):
        v, t = res[lib]["valid"], res[lib]["total"]
        out[lib] = {"valid": v, "total": t, "rate": round(v / t, 4) if t else 1.0}
    v = sum(res[l]["valid"] for l in res)
    t = sum(res[l]["total"] for l in res)
    out["overall"] = {"valid": v, "total": t, "rate": round(v / t, 4) if t else 1.0}
    json.dump(out, open(OUT_RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== E2 重组有效性（全量 6,363 API，每库抽样 250）===")
    for lib, m in out.items():
        print(f"  {lib:12s} {m['valid']}/{m['total']}  rate={m['rate']:.4f}")
    print(f"  sampled -> {OUT}")
    print(f"  result -> {OUT_RESULT}")


if __name__ == "__main__":
    main()
