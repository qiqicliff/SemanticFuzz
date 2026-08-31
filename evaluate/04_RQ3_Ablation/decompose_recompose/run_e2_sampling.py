#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2 — Recombination Validity (paper protocol):
    "randomly sampled 1,000 recomposed combinations from U (250 per library)".

U is the recomposer's valid combination space (the full Cartesian product of the
predicted value spaces, pruned by the predicted same-dtype bindings). From U we
randomly sample 250 combinations per library (seed = 42), store all 1,000 in a
document, then judge each with the STRICT three-step validity predicate
(type compatibility + value-type consistency + dependency/value-range) and
report the final validity rate.
"""

import itertools
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
import sys
sys.path.insert(0, SF_ROOT)
sys.path.insert(0, HERE)

from run_evaluation import _check_valid, _subtype  # noqa: E402

GOLD_VS = os.path.join(HERE, "gold", "gold_value_space.json")
GOLD_BD = os.path.join(HERE, "gold", "gold_boundary.json")
PRED = os.path.join(HERE, "data", "predicted.json")
OUT_SAMPLED = os.path.join(HERE, "data", "e2_sampled_1000.json")
OUT_RESULT = os.path.join(HERE, "data", "e2_sampling_result.json")

SEED = 42
PER_LIB = 250


def _pred_same_dtype_valid(assign, pred_sd):
    """Recomposer's own pruning: same-dtype groups share one subtype."""
    for g in pred_sd or []:
        seen = {_subtype(assign[p]) for p in g if p in assign}
        if len(seen) > 1:
            return False
    return True


def enumerate_U(api, pred_param, pred_sd, cap=200000):
    """Enumerate the recomposer's valid combination space U for one API."""
    names = list(pred_param.keys())
    if not names:
        return [{}]
    val_lists = [pred_param[n] if isinstance(pred_param[n], list) and pred_param[n]
                 else ["默认"] for n in names]
    total = 1
    for vl in val_lists:
        total *= len(vl)
    if total > cap:
        # too large to enumerate fully: return an empty marker (sampling will
        # skip these; for the 40-API benchmark this should not trigger)
        return []
    U = []
    for combo in itertools.product(*val_lists):
        assign = dict(zip(names, combo))
        if _pred_same_dtype_valid(assign, pred_sd):
            U.append(assign)
    return U


def main():
    gold_vs = json.load(open(GOLD_VS, encoding="utf-8"))
    gold_bd = json.load(open(GOLD_BD, encoding="utf-8"))
    pred = json.load(open(PRED, encoding="utf-8"))

    rng = random.Random(SEED)
    sampled = []  # list of {library, api, assign, strict_valid}

    for lib in ("torch", "tensorflow", "oneflow", "paddle"):
        # pool U across the 10 APIs of this library
        pool = []
        for api, g in gold_vs.items():
            if api.split(".")[0] != lib:
                continue
            pr = pred.get(api) or {}
            pred_param = pr.get("param", {}) or {}
            pred_sd = (pr.get("compatibility", {}) or {}).get("same_dtype", [])
            for assign in enumerate_U(api, pred_param, pred_sd):
                pool.append((api, assign))
        # sample PER_LIB (or all if fewer)
        chosen = rng.sample(pool, min(PER_LIB, len(pool))) if pool else []
        for api, assign in chosen:
            strict = _check_valid(assign, gold_vs[api]["param"], gold_bd[api])
            sampled.append({"library": lib, "api": api, "assign": assign,
                            "strict_valid": strict})

    # store all sampled combinations
    json.dump(sampled, open(OUT_SAMPLED, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # aggregate validity rate per library + overall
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

    print("=== E2 重组有效性（抽样 1000，每库 250）===")
    for lib, m in out.items():
        print(f"  {lib:12s} {m['valid']}/{m['total']}  rate={m['rate']:.4f}")
    print(f"  sampled combinations stored -> {OUT_SAMPLED}")
    print(f"  result -> {OUT_RESULT}")


if __name__ == "__main__":
    main()
