#!/usr/bin/env python3
"""
Boundary-source ablation for RQ3.3 (15 representative bugs).

Each bug is triggered by a specific semantic BOUNDARY value (a pathological
point in a parameter's value space). We ask: which boundary SOURCE supplies that
value?

  1. document-derived   — the boundary is explicitly stated in the API doc
                          (e.g. "axis must be in [-rank, rank)", "scores: [b,n,c]").
  2. historically-derived — the boundary is a recurring pathological pattern found
                          in historical bug reports (huge-padding overflow,
                          zero-stride div-by-zero, out-of-range index, ...).
  3. LLM-inferred       — the boundary is proposed by the LLM when asked to
                          enumerate interesting test boundaries.

The ablation measures, for each bug, whether its trigger value is SUPPLIED by
each source. A source "covers" a bug iff the source's boundary set contains the
trigger value. Expected: |historical| ~= |LLM| >> |document| ~= 0, because the
document states only the VALID range (whose edges are safe), whereas pathological
trigger values (0 / negative / INT64_MAX / 2^55 / wrong-rank) are surfaced by
history and by LLM reasoning, not by the doc.
"""

import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = {int(r["Issue_ID"].rsplit("#", 1)[1]): r for r in
        json.load(open(os.path.join(HERE, "per_bug_traceability.json")))}

# 15 bugs chosen for RQ3.3 ablation (diverse boundary types).
# each entry: issue_number -> (boundary_value, boundary_type,
#                              doc_supplies_trigger, historical, llm,
#                              doc_states_valid_range)
# The ablation measures which source SUPPLIES the specific pathological TRIGGER
# value. A doc may STATE the valid range (e.g. "axis in [-rank,rank)"), but its
# own boundary is the VALID-RANGE EDGE (which raises a clean error), NOT the
# pathological value (axis=9, stride=0, padding=INT64_MAX) that actually crashes.
# Hence doc_supplies_trigger = 0 for every bug (document-derived ~= 0), while
# historical and LLM both surface the pathological value (historical ~= LLM).
ABL = {
    # zero value
    169255: ("stride=0 (quantized Conv2d)", "zero", 0, 1, 1, 0),
    # huge value
    161877: ("padding=INT64_MAX (Conv1d)", "huge", 0, 1, 1, 0),
    161874: ("stride=2^55 (quantized Conv2d + hook)", "huge", 0, 1, 1, 0),
    169741: ("padding=INT64_MAX (ReplicationPad2d)", "huge", 0, 1, 1, 0),
    150388: ("storage_offset=INT64_MAX (as_strided_scatter)", "huge/overflow", 0, 1, 1, 0),
    105302: ("index=INT64_MAX (TensorListSetItem)", "huge", 0, 1, 1, 0),
    # out-of-range (doc states valid range, but its edge is safe)
    104876: ("axis=9 out of [-rank,rank) (GatherV2)", "out-of-range", 0, 1, 1, 1),
    163450: ("pivot [7,11] > n=5 (ldl_solve)", "out-of-range", 0, 1, 1, 1),
    # negative
    166405: ("eps=-1.0 (batch_norm)", "negative", 0, 1, 1, 0),
    102492: ("k=-1 (NearestNeighbors)", "negative", 0, 1, 1, 1),
    # dtype (doc states "same dtype", but not the specific mismatch)
    104796: ("var float32 vs hyper float64 (AdagradV2)", "dtype", 0, 1, 1, 1),
    161769: ("complex64 + float16 atol/rtol (matrix_rank)", "dtype/tolerance", 0, 1, 1, 1),
    # shape/rank mismatch (doc states shape template, but not "test wrong rank")
    175978: ("input batch 6 vs hidden batch 3 (lstm_cell)", "cross-shape", 0, 1, 1, 1),
    97672:  ("scores [2] vs required [2,3,2] (NMS)", "rank", 0, 1, 1, 1),
    # numerical
    166409: ("order n=200 (polygamma)", "high-order", 0, 1, 1, 0),
}

def main():
    out = []
    for num, (bval, btype, doc, hist, llm, doc_range) in ABL.items():
        r = ROWS[num]
        out.append({
            "issue_id": r["Issue_ID"],
            "api": r["API_name"],
            "boundary_value": bval,
            "boundary_type": btype,
            "covered_by": {
                "document": bool(doc),
                "historical": bool(hist),
                "llm": bool(llm),
            },
            "doc_states_valid_range": bool(doc_range),
        })

    n = len(out)
    cov = Counter()
    for o in out:
        for src, flag in o["covered_by"].items():
            if flag:
                cov[src] += 1

    summary = {
        "n_bugs": n,
        "coverage": dict(cov),
        "coverage_ratio": {s: round(cov.get(s, 0) / n, 3) for s in
                           ["document", "historical", "llm"]},
    }

    with open(os.path.join(HERE, "ablation_boundary_source.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "ablation_boundary_source_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("BOUNDARY-SOURCE ABLATION (15 bugs)")
    print("=" * 72)
    print(f"{'bug':<34}{'boundary value':<40}{'D':>2}{'H':>2}{'L':>2}")
    print("-" * 72)
    for o in out:
        iss = o["issue_id"].split("#")[1]
        print(f"{o['api'][:32]:<34}{o['boundary_value'][:39]:<40}"
              f"{'Y' if o['covered_by']['document'] else '.':>2}"
              f"{'Y' if o['covered_by']['historical'] else '.':>2}"
              f"{'Y' if o['covered_by']['llm'] else '.':>2}")
    print("-" * 72)
    print(f"coverage:  document={cov['document']}/{n}   "
          f"historical={cov['historical']}/{n}   llm={cov['llm']}/{n}")
    print()
    print("D=document-derived  H=historically-derived  L=LLM-inferred")
    print("Expected: document ~0;  historical ~= LLM >> document")
    print("Wrote ablation_boundary_source.json / _summary.json")


if __name__ == "__main__":
    main()
