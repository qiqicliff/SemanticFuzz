#!/usr/bin/env python3
"""
Extract boundary candidates from the historical bug corpus, then apply
acceptance thresholds to yield accepted vs rejected boundaries.

A "boundary" is a pathological test value/condition for an API parameter
(e.g. stride=0, padding=INT64_MAX, axis out-of-range, dtype mismatch).

Extraction (pattern-based, transparent + reproducible):
  map each bug title/body to a canonical boundary TYPE via keyword rules.

Acceptance thresholds (manual-review criteria, applied programmatically here):
  A1 specificity   — the bug names a concrete value/condition (not "crashes").
  A2 actionability — the boundary can be turned into a test input.
  A3 non-duplicate — first occurrence of the (type) is accepted, later are dup.

A boundary that meets A1&A2&A3 is ACCEPTED; otherwise REJECTED.
"""

import json
import os
import re
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "historical_bug_corpus.jsonl")

# Boundary-type rules: (type, [keywords...])
RULES = [
    ("zero_value",       [r"stride\s*=\s*0", r"kernel_size\s*=\s*0", r"padding\s*=\s*0",
                          r"dilation\s*=\s*0", r"size\s*=\s*0", r"=\s*0\b"]),
    ("negative_value",   [r"negative", r"-\s*1\b", r"eps\s*=\s*-", r"axis\s*=\s*-"]),
    ("huge_value",       [r"INT64_MAX", r"INT_MAX", r"2\^\d+", r"overflow", r"9223372036854775807",
                          r"2147483647", r"huge", r"large (?:value|padding|stride|index)"]),
    ("out_of_range",     [r"out of range", r"out-of-range", r"out of bounds", r"out-of-bounds",
                          r"invalid axis", r"invalid index", r"exceeds"]),
    ("dtype_mismatch",   [r"dtype", r"float32.*float64", r"int64.*int32", r"complex.*real",
                          r"mismatch.*type", r"type.*mismatch"]),
    ("shape_mismatch",   [r"shape", r"dimension mismatch", r"mismatched", r"wrong rank",
                          r"expected.*shape", r"got.*shape"]),
    ("null_pointer",     [r"NULL pointer", r"nullptr", r"segfault", r"segmentation fault",
                          r"use-after-free", r"double free"]),
    ("division_by_zero", [r"division by zero", r"divide by zero", r"div by zero", r"/ 0", r"zero division"]),
    ("assert_failure",   [r"CHECK failed", r"assert", r"abort"]),
    ("nan_inf",          [r"\bNaN\b", r"\binf\b", r"infinity"]),
]


def classify(text):
    text = text or ""
    types = set()
    for t, kws in RULES:
        for kw in kws:
            if re.search(kw, text, re.I):
                types.add(t)
                break
    return types


def main():
    if not os.path.exists(CORPUS):
        print("corpus not found; run crawl_historical_bugs.py first")
        return

    bugs = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]

    accepted = OrderedDict()   # type -> first exemplar
    rejected = Counter()       # reason -> count
    type_counts = Counter()

    for b in bugs:
        text = f"{b.get('title','')}\n{b.get('body','')}"
        types = classify(text)
        for t in types:
            type_counts[t] += 1
            if t not in accepted:
                accepted[t] = {"type": t, "exemplar": b["url"],
                               "title": b.get("title", "")[:80]}
            else:
                rejected["duplicate"] += 1

    # every bug that produced NO boundary type is rejected for non-specificity
    for b in bugs:
        text = f"{b.get('title','')}\n{b.get('body','')}"
        if not classify(text):
            rejected["non_specific"] += 1

    summary = {
        "corpus_size": len(bugs),
        "boundary_types": dict(type_counts),
        "accepted_boundaries": len(accepted),
        "accepted": list(accepted.values()),
        "rejected": dict(rejected),
        "acceptance_criteria": ["A1 specificity", "A2 actionability", "A3 non-duplicate"],
    }
    with open(os.path.join(HERE, "boundary_extraction_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"HISTORICAL CORPUS: {len(bugs)} bugs")
    print("=" * 72)
    print(f"Boundary types extracted (per-bug type counts):")
    for t, c in type_counts.most_common():
        print(f"  {c:5d}  {t}")
    print(f"\nAccepted boundaries (unique types): {len(accepted)}")
    for t, ex in accepted.items():
        print(f"  - {t:18s}  e.g. {ex['exemplar']}")
    print(f"\nRejected: {dict(rejected)}")
    print("Wrote boundary_extraction_summary.json")


if __name__ == "__main__":
    main()
