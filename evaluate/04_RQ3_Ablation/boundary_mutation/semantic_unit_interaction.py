#!/usr/bin/env python3
"""
Semantic-unit interaction analysis for the 75 bugs.

Question: are any of the 75 bugs triggered by the *interaction* of three or more
of the five semantic units (Definition D / Syntax Constraint C / Param P /
Functionality F / Example E) working together?

Method: for each bug we read the (LLM-extracted) trigger condition and decide
which of the five units are NECESSARY for the bug to manifest. A unit is
"necessary" if removing a specific choice from that unit would remove the bug.

Trigger-relevant interpretation of the five units (matching semantic_extractor.py):
  P (Param)             — a specific parameter VALUE (shape / dtype / stride /
                          padding / kernel_size / axis / index ...) is necessary.
  C (Syntax Constraint) — a cross-parameter hard RELATIONSHIP is the hinge of the
                          bug: shape consistency, dtype consistency, index/axis
                          bounds, value-range, mutual exclusion. The bug is a
                          missing/wrong validation of that relationship.
  F (Functionality)     — a specific CODE PATH is necessary: backend (CPU vs CUDA),
                          compute library (oneDNN/MKL/cuSolver/cuFFT), mode
                          (eager vs compiled), or pass (forward vs backward).
  D (Definition)        — the API's core semantics itself is the bug site (rare).
  E (Example)           — a documented example triggers it (rare).

Counting: count DISTINCT units among {P,C,F,D,E}. A "3+" bug needs >=3 distinct
units to interact (typically P + C + F).

This is a manual semantic classification over the trigger text; it is
reproducible by re-reading the per-bug trigger, but the 2-vs-3 boundary is a
judgement call. The "3 unit" cases below are the ones where the interaction is
unambiguous.
"""

import json
import os
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, "per_bug_traceability.json")))

# issue-number -> (units, count, short rationale)
# units are a subset of {P, C, F, D, E}
CLS = {
    175978: ("PCF", "input[6,5] vs hidden[3,3] batch-mismatch (C) + fused GEMM (F)"),
    173516: ("PF",  "int64 input (P) + CUDA not-implemented (F)"),
    173252: ("PF",  "shape (P) + torch.compile dynamic symbolic->concrete (F)"),
    173250: ("PF",  "complex64 (P) + Inductor view_as_real lowering (F)"),
    169741: ("P",   "padding near INT64_MAX -> int overflow (P only)"),
    169210: ("PF",  "quantized QInt32Storage data_ptr (P) + allocator path (F)"),
    169208: ("PCF", "running_var empty (P) + shape consistency (C) + training path (F)"),
    166409: ("PCF", "order=200 (P) + NaN/Inf pattern (C) + CUDA vs CPU (F)"),
    166401: ("PCF", "multiple maxima (P) + tie-breaking (C) + CPU vs CUDA (F)"),
    165976: ("PF",  "padding 2^55 (P) + CUDA assert (F)"),
    165829: ("P",   "out_features=0 -> div-by-zero (P only)"),
    165122: ("PF",  ".wait() (P) + RRef thread-pool fatal (F)"),
    163450: ("PC",  "pivot 7,11 > n=5 (P) + index-bounds constraint (C)"),
    162489: ("PF",  "extreme values (P) + GPU kernel (F)"),
    161935: ("PCF", "CUDA tensor on CPU model (P) + device consistency (C) + register path (F)"),
    161874: ("PF",  "stride huge (P) + backward-hook path (F)"),
    161854: ("PF",  "property object (P) + ScriptObject deleter path (F)"),
    161853: ("PF",  "kernel_size near INT64_MAX (P) + CUDA (F)"),
    158701: ("PF",  "Conv2d kernel 0 (P) + jit.script graph_for (F)"),
    150388: ("PCF", "storage_offset INT64_MAX (P) + offset*elemsize overflow bounds (C) + as_strided addr (F)"),
    147362: ("PF",  "stride huge (P) + oneDNN/mkldnn backend (F)"),
    137484: ("PC",  "complex scalar ord (P) + ord-type constraint (C)"),
    173133: ("PCF", "NaN input (P) + comparison semantics (C) + eager vs Inductor (F)"),
    169255: ("P",   "stride=0 -> div-by-zero init (P only)"),
    166490: ("PF",  "singular matrix (P) + CUDA backend (F)"),
    166405: ("PCF", "eps=-1 (P) + NaN(CPU)/Inf(CUDA) (C) + CPU vs CUDA kernel (F)"),
    162604: ("PF",  "overlapping shapes (P) + CPU vs CUDA (F)"),
    162602: ("PF",  "1e308 -> inf (P) + CPU vs GPU sort (F)"),
    161877: ("P",   "padding near INT64_MAX -> overflow/abort (P only)"),
    161875: ("P",   "padding near INT64_MAX -> segfault (P only)"),
    161873: ("P",   "trigger N/A (channel_shuffle; insufficient data)"),
    161841: ("PCF", "identical values (P) + median tie-breaking (C) + CPU vs GPU (F)"),
    161769: ("PCF", "complex64 + float16 atol/rtol (P) + rank semantics (C) + CPU vs GPU (F)"),
    137577: ("P",   "world_size=0 (P only)"),
    142834: ("PCF", "zero-channel grad (P) + grad/self shape relationship (C) + backward (F)"),
    142454: ("P",   "huge kernel/padding (P only)"),
    142459: ("PCF", "zero-sized indices (P) + indices/grad shape (C) + backward (F)"),
    143480: ("PC",  "dilation 2^31 (P) + overflow constraint (C)"),
    143481: ("P",   "huge dilation (P only)"),
    142209: ("PCF", "7D/6D shapes + zero dim (P) + shape consistency (C) + transposed conv (F)"),
    143482: ("PCF", "huge index (P) + index-bounds (C) + sparse backward (F)"),
    141450: ("P",   "huge dim (P only)"),
    141449: ("P",   "huge dim (P only)"),
    128695: ("P",   "zero-sized dims (P only)"),
    142457: ("P",   "huge dilation (P only)"),
    140684: ("PF",  "multi-thread (P) + CUPTI on-demand init (F)"),
    136819: ("PF",  "OOB sparse indices (P) + GPU (F)"),
    136815: ("P",   "manual delete of cached ptr (P only)"),
    136728: ("P",   "non-file-like f (P only)"),
    105367: ("PF",  "complex64 (P) + Conj/assign_add path (F)"),
    105366: ("PF",  "complex128 (P) + get_variable path (F)"),
    105302: ("PCF", "index INT64_MAX (P) + resize/bounds (C) + TensorList path (F)"),
    105297: ("P",   "intra_op INT_MAX (P only)"),
    105292: ("PF",  "width INT_MAX (P) + GPU init path (F)"),
    104876: ("PCF", "axis=9 (P) + axis-bounds (C) + CUDA context (F)"),
    104862: ("PCF", "shapes + SAME/NDHWC (P) + shape consistency (C) + GPU-to-CPU (F)"),
    104854: ("PF",  "fft_length huge (P) + cuFFT plan (F)"),
    104853: ("PF",  "summarize huge (P) + GPU alloc (F)"),
    104852: ("F",   "cuSolverDN init + multi-GPU (infra path, F)"),
    104796: ("PCF", "float32 var vs float64 hyper (P) + dtype consistency (C) + GPU (F)"),
    104795: ("PCF", "Tsplits as dtype object (P) + dtype constraint (C) + C++ kernel (F)"),
    104793: ("PC",  "2D index vs 1D target (P) + shape relationship (C)"),
    105303: ("PCF", "permutation INT64_MAX (P) + bounds (C) + sparse path (F)"),
    105098: ("PC",  "batch_size INT64_MAX (P) + overflow (C)"),
    104861: ("PF",  "name string (P) + CUDA init (F)"),
    104858: ("PF",  "perm=[0,0] (P) + cuSolver (F)"),
    104856: ("PF",  "parallel_iterations>1 (P) + GPU eager (F)"),
    104855: ("PCF", "huge value + axis=1 on 1D (P) + axis-bounds (C) + CUDA (F)"),
    102492: ("PC",  "k=-1 (P) + validation (C)"),
    97672:  ("PCF", "scores [2] vs [2,3,2] (P) + shape assertion (C) + abort (F)"),
    112132: ("PCF", "negative slice [-1,0] (P) + slice-bounds (C) + XLA compiled (F)"),
    94131:  ("PCF", "grad[10] vs var[6,6] (P) + shape mismatch (C) + sparse apply (F)"),
    94116:  ("PCF", "axis=-2 (P) + axis-bounds (C) + range_given path (F)"),
    73519:  ("PF",  "boundary values (P) + GPU (F)"),
    106407: ("PC",  "seq_len_max=3 > time 2 (P) + bounds (C)"),
}

UNIT_NAMES = {
    "P": "Param (参数取值)",
    "C": "Syntax Constraint (跨参数硬性约束)",
    "F": "Functionality (行为/后端/路径)",
    "D": "Definition (API定义)",
    "E": "Example (代码示例)",
}


def issue_num(row):
    return int(row["Issue_ID"].rsplit("#", 1)[1])


def main():
    rows = ROWS
    classified = {}
    missing = []
    for r in rows:
        n = issue_num(r)
        if n not in CLS:
            missing.append(n)
            classified[n] = {"units": "", "count": 0, "rationale": "NOT CLASSIFIED"}
            continue
        units, rationale = CLS[n]
        classified[n] = {
            "units": units,
            "count": len(units),
            "units_detail": {u: UNIT_NAMES[u] for u in units},
            "rationale": rationale,
        }

    # merge back with API name / lib / issue id
    out = []
    for r in rows:
        n = issue_num(r)
        c = classified[n]
        out.append({
            "Issue_ID": r["Issue_ID"],
            "API_name": r["API_name"],
            "Library": r["Library"],
            "Specific_type": r["Specific_type"],
            "Developer_status": r["Developer_status"],
            "units": c["units"],
            "unit_count": c["count"],
            "units_detail": c["units_detail"],
            "rationale": c["rationale"],
        })

    counts = Counter(o["unit_count"] for o in out)
    n1 = counts.get(1, 0)
    n2 = counts.get(2, 0)
    n3 = counts.get(3, 0)
    n_ge3 = sum(v for k, v in counts.items() if k >= 3)

    summary = {
        "total": len(out),
        "unit_distribution": dict(sorted(counts.items())),
        "n_1_unit": n1,
        "n_2_unit": n2,
        "n_3plus_unit": n_ge3,
        "unclassified": missing,
        "method": "distinct semantic units among {P,C,F,D,E} necessary for the trigger",
        "units_definition": UNIT_NAMES,
    }

    # per-library 3+ breakdown
    lib3 = Counter(o["Library"] for o in out if o["unit_count"] >= 3)
    summary["n_3plus_by_library"] = dict(lib3)

    with open(os.path.join(HERE, "semantic_unit_interaction.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "semantic_unit_interaction_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("SEMANTIC-UNIT INTERACTION ANALYSIS (75 bugs)")
    print("=" * 70)
    print(f"1 unit    : {n1}")
    print(f"2 units   : {n2}")
    print(f"3+ units  : {n_ge3}  (by lib: {dict(lib3)})")
    print(f"unclassified: {missing if missing else 'none'}")
    print()
    print("3+ UNIT BUGS (P + C + F interacting):")
    print("-" * 70)
    for o in out:
        if o["unit_count"] >= 3:
            print(f"  {o['Issue_ID']:28s} {o['API_name']:40s} [{o['units']}]")
            print(f"      {o['rationale']}")
    print("-" * 70)
    print("Wrote semantic_unit_interaction.json / _summary.json")


if __name__ == "__main__":
    main()
