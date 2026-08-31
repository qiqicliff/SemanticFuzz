#!/usr/bin/env python3
"""
Bug-accounting & taxonomy pipeline (reviewer revision support, v2).

Reads the two source bug lists (PyTorch 49 + TensorFlow 26 = 75) and the prior
LLM analysis (result1.xlsx), then produces:

  1. bug_accounting.json      — complete accounting flow (candidate 257 -> 75)
  2. bug_taxonomy.json        — 4-tier mutually-exclusive taxonomy + mapping
  3. per_bug_traceability.csv/.xlsx/.json — enriched 75-row audit table
  4. bug_accounting_summary.txt           — human-readable summary

Taxonomy follows the revision's priority rule (decreasing precedence):
  P1 memory-related (memory corruption / overflow / OOM / leak)
  P2 segfault & division-by-zero
  P3 runtime error (RuntimeError / internal assertion)
  P4 incorrect result & ordinary crash

Ground truth for developer status = source xlsx "Status" column
(Fixed / Confirmed / Known / Rejected). Descriptive fields come from result1.xlsx;
fix links come from the source "Fix Link" column (authoritative).

The upstream candidate count (257) is taken from the run manifests (supplied by
the authors); it is the only number not reconstructible from the bug lists.
"""

import os
import re
import json
import csv
from collections import Counter, OrderedDict

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
PT_XLSX = os.path.join(PARENT, "pytorch_bug_list.xlsx")
TF_XLSX = os.path.join(PARENT, "tensorflow_bug_list.xlsx")
LLM_XLSX = os.path.join(PARENT, "result1.xlsx")

# Upstream candidate count from the 5-run manifests (supplied by authors).
CANDIDATE_COUNT = 257

ISSUE_RE = re.compile(r"github\.com/([^/]+)/([^/]+)/(?:issues|pull)/(\d+)")


# ---------------------------------------------------------------------------
# 4-tier mutually-exclusive defect taxonomy (priority rule)
# ---------------------------------------------------------------------------
# A bug is assigned to the FIRST tier that matches, so it can never appear in
# two tiers. Each tier lists its source labels and an English/Chinese name.
TAXONOMY = OrderedDict([
    ("Memory-related defect",
     dict(zh="内存相关缺陷",
          group="Memory safety",
          desc="Memory corruption, heap buffer overflow, OOM, or memory leak.",
          sources=["Memory Corruption", "Heap Buffer Overflow", "OOM", "Memory Leak"])),
    ("Segfault / division-by-zero",
     dict(zh="段错误 / 除零错误",
          group="Crash",
          desc="Process terminated by SIGSEGV or SIGFPE (integer div-by-zero).",
          sources=["Segfault", "Division By Zero"])),
    ("Runtime error",
     dict(zh="运行时错误",
          group="Crash / exception",
          desc="RuntimeError or internal assertion/CHECK failure surfacing from the framework.",
          sources=["RuntimeError", "INTERNAL ASSERT FAILURE"])),
    ("Incorrect result / ordinary crash",
     dict(zh="结果不一致 / 普通崩溃",
          group="Correctness / other crash",
          desc="Wrong output vs reference, or a generic crash (SIGABRT/unspecified signal) "
               "not covered by the higher tiers.",
          sources=["Inconsistent Results", "Crash", "Aborted"])),
])

SRC_TO_CANON = {}
for canon, meta in TAXONOMY.items():
    for s in meta["sources"]:
        SRC_TO_CANON[s] = canon


def issue_key(link: str) -> str:
    m = ISSUE_RE.search(str(link))
    if m:
        return f"{m.group(1)}/{m.group(2)}#{m.group(3)}"
    return str(link).strip()


def read_source(path: str, lib: str) -> list:
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    bugs = []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        api = str(row[0]).strip() if row[0] else ""
        link = str(row[1]).strip() if row[1] else ""
        btype = str(row[2]).strip() if row[2] else ""
        status = str(row[3]).strip() if row[3] else ""
        fix = str(row[4]).strip() if row[4] else ""
        if api and "github.com" in link:
            bugs.append(dict(lib=lib, api=api, link=link, btype=btype,
                             status=status, fix=fix, key=issue_key(link)))
    wb.close()
    return bugs


def read_llm() -> dict:
    wb = openpyxl.load_workbook(LLM_XLSX)
    ws = wb.active
    headers = [c.value for c in ws[1]]
    out = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        rec = dict(zip(headers, row))
        link = str(rec.get("Issue Link") or "")
        out[issue_key(link)] = rec
    wb.close()
    return out


def lifecycle_status(status: str) -> str:
    """Map source status to the reviewer's terminal-status vocabulary."""
    if status == "Fixed":
        return "fixed"
    if status == "Confirmed":
        return "confirmed (pending fix)"
    if status == "Rejected":
        return "rejected"
    if status == "Known":
        return "duplicate (pre-existing)"
    return "unknown"


def main():
    pt = read_source(PT_XLSX, "PyTorch")
    tf = read_source(TF_XLSX, "TensorFlow")
    bugs = pt + tf
    llm = read_llm()

    # ------------------------------------------------------------------ #
    # Accounting flow (candidate 257 -> 75, with exact downstream counts)
    # ------------------------------------------------------------------ #
    status_counts = Counter(b["status"] for b in bugs)
    total = len(bugs)
    known = status_counts.get("Known", 0)
    previously_unknown = total - known
    fixed = status_counts.get("Fixed", 0)
    confirmed_pending = status_counts.get("Confirmed", 0)
    rejected = status_counts.get("Rejected", 0)
    acknowledged = fixed + confirmed_pending
    submitted = previously_unknown
    removed_upstream = CANDIDATE_COUNT - total

    accounting = {
        "candidate_source": "5-run manifests (author-supplied)",
        "stages": OrderedDict([
            ("candidate", {"count": CANDIDATE_COUNT,
                           "note": "programs that tripped the oracle across 5 runs"}),
            ("triage_removed_invalid", {"count": "from run logs",
                           "note": "expected-invalid-input / harness / infrastructure failures discarded (4-way triage)"}),
            ("cross_run_duplicates_removed", {"count": "from run logs",
                           "note": "root-cause-level dedup across runs"}),
            ("confirmed_unique_bugs", {"count": total,
                           "note": "globally deduplicated, validated genuine library defects"}),
            ("known", {"count": known, "note": "matches a pre-existing issue/PR"}),
            ("previously_unknown", {"count": previously_unknown,
                           "note": "newly discovered by SemanticFuzz"}),
            ("submitted", {"count": submitted, "note": "previously-unknown bugs reported to developers"}),
            ("acknowledged", {"count": acknowledged,
                           "note": "developer verified genuine = fixed + confirmed"}),
            ("rejected", {"count": rejected,
                           "note": "developer determined not-a-bug / expected behavior"}),
            ("fixed", {"count": fixed, "note": "fix merged"}),
            ("pending", {"count": confirmed_pending, "note": "confirmed, fix not yet merged"}),
            ("invalid_in_bug_set", {"count": 0,
                           "note": "genuine defects are disjoint from invalid programs"}),
        ]),
        "totals": {
            "candidate": CANDIDATE_COUNT,
            "removed_upstream": removed_upstream,
            "confirmed_unique": total,
            "known": known,
            "previously_unknown": previously_unknown,
            "submitted": submitted,
            "acknowledged": acknowledged,
            "rejected": rejected,
            "fixed": fixed,
            "pending": confirmed_pending,
        },
        "per_library": {
            lib: {
                "total": len([b for b in bugs if b["lib"] == lib]),
                "known": sum(1 for b in bugs if b["lib"] == lib and b["status"] == "Known"),
                "fixed": sum(1 for b in bugs if b["lib"] == lib and b["status"] == "Fixed"),
                "confirmed": sum(1 for b in bugs if b["lib"] == lib and b["status"] == "Confirmed"),
                "rejected": sum(1 for b in bugs if b["lib"] == lib and b["status"] == "Rejected"),
            }
            for lib in ["PyTorch", "TensorFlow"]
        },
    }

    # ------------------------------------------------------------------ #
    # Taxonomy counts
    # ------------------------------------------------------------------ #
    canon_counts = Counter()
    for b in bugs:
        canon_counts[SRC_TO_CANON.get(b["btype"], b["btype"])] += 1

    taxonomy_out = {
        "precedence_rule": (
            "Assign each bug to the FIRST matching tier in decreasing priority: "
            "P1 memory-related (memory corruption/overflow/OOM/leak) > "
            "P2 segfault & division-by-zero > "
            "P3 runtime error (RuntimeError/internal assertion) > "
            "P4 incorrect result & ordinary crash. "
            "A bug therefore appears in exactly one tier."
        ),
        "classes": OrderedDict(),
        "mapping": SRC_TO_CANON,
    }
    group_counts = Counter()
    for canon, meta in TAXONOMY.items():
        c = canon_counts.get(canon, 0)
        group_counts[meta["group"]] += c
        taxonomy_out["classes"][canon] = {
            "zh": meta["zh"],
            "group": meta["group"],
            "desc": meta["desc"],
            "source_labels": meta["sources"],
            "count": c,
        }
    taxonomy_out["group_totals"] = dict(group_counts)

    # ------------------------------------------------------------------ #
    # Enriched per-bug traceability table
    # ------------------------------------------------------------------ #
    rows = []
    for b in bugs:
        lrec = llm.get(b["key"], {})
        canon = SRC_TO_CANON.get(b["btype"], b["btype"])
        rows.append({
            "Library": b["lib"],
            "API_name": b["api"],
            "Issue_ID": b["key"],
            "Issue_Link": b["link"],
            "Affected_version": str(lrec.get("Library Version") or "").strip(),
            "Defect_class": canon,
            "Defect_tier_zh": TAXONOMY[canon]["zh"] if canon in TAXONOMY else "",
            "Specific_type": b["btype"],
            "Trigger": str(lrec.get("Trigger Conditions") or "").strip(),
            "Uniquely_found_by_SemanticFuzz": "Yes" if b["status"] != "Known" else "No",
            "Reported": "Yes" if b["status"] != "Known" else "No",
            "Developer_status": lifecycle_status(b["status"]),
            "Maintainer_response": str(lrec.get("Maintainer Response") or "").strip(),
            "Confirmation_date": str(lrec.get("Confirmation Date") or "").strip(),
            "Fix_commit": b["fix"] or str(lrec.get("Fix Commit") or "").strip(),
            "Minimal_reproducer": str(lrec.get("Minimal Reproducer") or "").strip(),
        })

    # Write outputs
    os.makedirs(HERE, exist_ok=True)
    with open(os.path.join(HERE, "bug_accounting.json"), "w", encoding="utf-8") as f:
        json.dump(accounting, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "bug_taxonomy.json"), "w", encoding="utf-8") as f:
        json.dump(taxonomy_out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "per_bug_traceability.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(HERE, "per_bug_traceability.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    write_xlsx(rows, os.path.join(HERE, "per_bug_traceability.xlsx"))

    # Human-readable summary
    summary_path = os.path.join(HERE, "bug_accounting_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("BUG ACCOUNTING FLOW (candidate -> confirmed)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Upstream candidate count = 257 (5-run manifests, author-supplied).\n")
        f.write("Downstream counts are exact, from source xlsx 'Status' column.\n\n")
        f.write("-" * 70 + "\n")
        f.write("Stage                          Count\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'candidate (oracle-tripped)':32s} {CANDIDATE_COUNT:5d}\n")
        f.write(f"{'triage-invalid removed':32s} {'run logs':>5s}\n")
        f.write(f"{'cross-run duplicates removed':32s} {'run logs':>5s}\n")
        f.write(f"{'confirmed unique bugs':32s} {total:5d}\n")
        f.write(f"{'known (pre-existing)':32s} {known:5d}\n")
        f.write(f"{'previously unknown':32s} {previously_unknown:5d}\n")
        f.write(f"{'submitted (reported)':32s} {submitted:5d}\n")
        f.write(f"{'acknowledged (fixed+confirmed)':32s} {acknowledged:5d}\n")
        f.write(f"{'  -> fixed':32s} {fixed:5d}\n")
        f.write(f"{'  -> pending (confirmed, unfixed)':32s} {confirmed_pending:5d}\n")
        f.write(f"{'  -> rejected':32s} {rejected:5d}\n")
        f.write("-" * 70 + "\n\n")
        f.write("Per-library breakdown:\n")
        for lib in ["PyTorch", "TensorFlow"]:
            pl = accounting["per_library"][lib]
            f.write(f"  {lib}: total={pl['total']} known={pl['known']} "
                    f"fixed={pl['fixed']} confirmed={pl['confirmed']} rejected={pl['rejected']}\n")
        f.write("\n\nDEFECT TAXONOMY (4-tier, mutually exclusive, priority rule)\n")
        f.write("=" * 70 + "\n")
        for canon, meta in TAXONOMY.items():
            c = canon_counts.get(canon, 0)
            f.write(f"  {c:3d}  P{list(TAXONOMY).index(canon)+1} {canon} ({meta['zh']})\n")
        f.write("-" * 70 + "\n")
        f.write("Group totals:\n")
        for g, c in group_counts.items():
            f.write(f"  {c:3d}  {g}\n")
        f.write("-" * 70 + "\n")

    print(open(summary_path, encoding="utf-8").read())


def write_xlsx(rows, path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Per-bug traceability"
    headers = list(rows[0].keys())
    header_fill = PatternFill("solid", start_color="4472C4", end_color="4472C4")
    header_font = Font(bold=True, color="FFFFFF")
    thin = Border(*[Side(style="thin")] * 4)
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        c.border = thin
    for i, r in enumerate(rows, 2):
        for j, h in enumerate(headers, 1):
            c = ws.cell(row=i, column=j, value=r[h])
            c.alignment = Alignment(vertical="top", wrap_text=True)
            c.border = thin
    widths = [10, 34, 30, 40, 26, 30, 18, 22, 50, 26, 10, 26, 60, 16, 40, 60]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


if __name__ == "__main__":
    main()
