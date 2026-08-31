#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2 — Recombination Validity over 4 libraries (PyTorch / TensorFlow / OneFlow /
PaddlePaddle), sampling 25 combinations per library (100 total).

PyTorch / TensorFlow value spaces come from the full pipeline output
(evaluate/unit/output/{pt,tf}_decompose.jsonl). OneFlow / PaddlePaddle value
spaces are generated on the fly by the decomposer (step3) over their help
messages (program_gen/output/{oneflow,paddle}/{oneflow,paddle}_help.jsonl).

For each library we build the recomposer's valid combination space U (collapsed
same-dtype dimensions), sample 25 combinations (seed = 42), store all 100 in one
JSON, and judge each with a strict validity predicate (value-type consistency:
the assigned value's primary type must match the parameter's documented type).
"""

import itertools
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SF_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SF_ROOT)
sys.path.insert(0, HERE)

from evaluate.unit.step4_recombine import param_value_lists, collapse_dimensions  # noqa: E402
from evaluate.unit import step3_decompose  # noqa: E402
from run_evaluation import primary_types  # noqa: E402
from gold_extractor import extract_type_from_parens, infer_types_from_desc  # noqa: E402

OUT_SAMPLES = os.path.join(HERE, "data", "e2_all4_sampled_100.json")
OUT_RESULT = os.path.join(HERE, "data", "e2_all4_result.json")
SEED = 42
PER_LIB = 25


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


def strict_valid(assign, doc_types):
    for p, v in assign.items():
        if p not in doc_types:
            continue
        sv = str(v).strip().lower()
        if sv in ("默认", "none", "未标注类型"):
            continue
        dp = set()
        for t in doc_types[p]:
            dp |= primary_types(t)
        # neutral / unknown documented type -> cannot judge, treat as valid
        if not dp or dp == {"未标注类型"}:
            continue
        if not primary_types(v).issubset(dp):
            return False
    return True


def random_combinations(dims, n, rng):
    out = []
    for _ in range(n):
        assign = {}
        for names_i, vals in dims:
            vl = vals if vals else ["默认"]
            for k in names_i:
                assign[k] = rng.choice(vl)
        out.append(assign)
    return out


def decompose_help(help_path, out_path, max_workers=8):
    """Run the decomposer (step3) over a help JSONL, caching to out_path."""
    if os.path.exists(out_path):
        return load_jsonl(out_path)
    help_recs = load_jsonl(help_path)
    done = {}
    with open(out_path, "a", encoding="utf-8") as fout:
        def run(api, d):
            rec = step3_decompose.decompose_one(api, d.get("help_msg", ""), {})
            return api, rec or {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run, api, d): api for api, d in help_recs.items()}
            for fut in as_completed(futs):
                api, rec = fut.result()
                done[api] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return done


def doc_types_from_help(help_recs, decompose_recs):
    """Extract documented param types from the help message (param (type): or
    description keyword inference), for the value-type consistency check."""
    doc = {}
    for api, dec in decompose_recs.items():
        h = (help_recs.get(api) or {}).get("help_msg", "")
        dt = {}
        for p in (dec or {}).get("param", {}):
            ptypes = extract_type_from_parens(h, p)
            if not ptypes:
                # fall back: infer from the param's section description
                ptypes = infer_types_from_desc(_param_desc(h, p))
            dt[p] = ptypes
        doc[api] = dt
    return doc


def _param_desc(help_msg, pname):
    import re
    for line in (help_msg or "").split("\n"):
        m = re.match(rf"^\s*\|?\s*{re.escape(pname)}\s*(?:\([^)]*\))?\s*:\s*(.*)$", line)
        if m:
            return m.group(1)
    return ""


def sample_and_judge(lib, decompose_recs, doc_types, rng, out):
    apis = []
    for api, dec in decompose_recs.items():
        compat = (dec or {}).get("compatibility") or {}
        param_vs = param_value_lists({}, dec)  # value spaces from decompose only
        dims = collapse_dimensions(param_vs, compat)
        size = 1
        for _, vals in dims:
            size *= max(1, len(vals))
        apis.append((api, dims, doc_types.get(api, {}), size))
    total_u = sum(s for *_, s in apis)
    n = min(PER_LIB, len(apis))
    for _ in range(n):
        if total_u == 0:
            break
        r = rng.uniform(0, total_u)
        acc = 0
        for api, dims, dt, size in apis:
            acc += size
            if r <= acc:
                assign = random_combinations(dims, 1, rng)[0]
                out.append({"library": lib, "api": api, "assign": assign,
                            "strict_valid": strict_valid(assign, dt)})
                break


def main():
    # PT / TF from full pipeline
    pt_ext = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/pt_extract.jsonl"))
    tf_ext = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/tf_extract.jsonl"))
    pt_dec = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/pt_decompose.jsonl"))
    tf_dec = load_jsonl(os.path.join(SF_ROOT, "evaluate/unit/output/tf_decompose.jsonl"))

    def doc_types_from_extract(ext):
        dt = {}
        for api, d in ext.items():
            sem = d.get("semantics", {}) or {}
            dt[api] = {p: (info.get("values") or []) for p, info in (sem.get("param") or {}).items()
                       if isinstance(info, dict)}
        return dt

    # OneFlow / PaddlePaddle: decompose on the fly
    of_help = load_jsonl(os.path.join(SF_ROOT, "program_gen/output/oneflow/oneflow_help.jsonl"))
    pd_help = load_jsonl(os.path.join(SF_ROOT, "program_gen/output/paddle/paddle_help.jsonl"))
    print("decomposing OneFlow ...")
    of_dec = decompose_help(os.path.join(SF_ROOT, "program_gen/output/oneflow/oneflow_help.jsonl"),
                            os.path.join(HERE, "data", "of_decompose.jsonl"))
    print("decomposing PaddlePaddle ...")
    pd_dec = decompose_help(os.path.join(SF_ROOT, "program_gen/output/paddle/paddle_help.jsonl"),
                            os.path.join(HERE, "data", "pd_decompose.jsonl"))

    of_dt = doc_types_from_help(of_help, of_dec)
    pd_dt = doc_types_from_help(pd_help, pd_dec)

    rng = random.Random(SEED)
    sampled = []
    sample_and_judge("torch", pt_dec, doc_types_from_extract(pt_ext), rng, sampled)
    sample_and_judge("tensorflow", tf_dec, doc_types_from_extract(tf_ext), rng, sampled)
    sample_and_judge("oneflow", of_dec, of_dt, rng, sampled)
    sample_and_judge("paddle", pd_dec, pd_dt, rng, sampled)

    json.dump(sampled, open(OUT_SAMPLES, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    from collections import defaultdict
    res = defaultdict(lambda: {"valid": 0, "total": 0})
    for s in sampled:
        res[s["library"]]["total"] += 1
        res[s["library"]]["valid"] += int(s["strict_valid"])
    out = {}
    for lib in ("torch", "tensorflow", "oneflow", "paddle"):
        v, t = res[lib]["valid"], res[lib]["total"]
        out[lib] = {"valid": v, "total": t, "rate": round(v / t, 4) if t else 1.0}
    v = sum(res[l]["valid"] for l in res)
    t = sum(res[l]["total"] for l in res)
    out["overall"] = {"valid": v, "total": t, "rate": round(v / t, 4) if t else 1.0}
    json.dump(out, open(OUT_RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== E2 重组有效性（4 库各 25，共 100）===")
    for lib, m in out.items():
        print(f"  {lib:12s} {m['valid']}/{m['total']}  rate={m['rate']:.4f}")
    print(f"  sampled -> {OUT_SAMPLES}")
    print(f"  result -> {OUT_RESULT}")


if __name__ == "__main__":
    main()
