#!/usr/bin/env python3
"""
gen_report.py - Merge .profraw files and emit a per-file C++ line-coverage
                report, filtered to kernel directories of interest.

Pipeline (matches FlashFuzz):
    1. llvm-profdata merge -sparse  ->  merged.profdata
    2. llvm-cov report  (compact text table) -> per-file line coverage
    3. filter + aggregate by path substring(s), write summary + per-file CSV

Uses `llvm-cov report` (NOT `llvm-cov export`): the export JSON for a 2GB
instrumented .so is ~2.7GB and slow to parse; the report table is instant.

Usage:
    python gen_report.py \
        --profraw-dir /path/to/out \
        --binary /path/to/libtorch_cpu.so \
        --require "aten/src/ATen/native" \
        --out-dir /path/to/report
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def llvm_tool(name: str) -> str:
    import shutil
    p = shutil.which(name)
    if not p:
        print(f"Error: '{name}' not on PATH (is the LLVM toolchain active?)", file=sys.stderr)
        sys.exit(1)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profraw-dir", required=True)
    ap.add_argument("--binary", action="append", required=True,
                    help="instrumented .so to report on (repeatable)")
    ap.add_argument("--require", action="append", default=[],
                    help="path substring a file must contain to be counted (repeatable = AND)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--profdata-name", default="merged.profdata")
    ap.add_argument("--merge-jobs", type=int, default=8,
                    help="parallelism for llvm-profdata merge (lower = less RAM; "
                         "global-coverage TF has 3.7M lines and OOMs at -j48)")
    args = ap.parse_args()

    profraw_dir = Path(args.profraw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profraws = sorted(profraw_dir.glob("*.profraw"))
    profdata = out_dir / args.profdata_name

    if not profdata.exists():
        if not profraws:
            print(f"No .profraw files in {profraw_dir} and no {profdata}")
            sys.exit(1)
        print(f"[merge] {len(profraws)} .profraw -> {profdata}")
        subprocess.run(
            [llvm_tool("llvm-profdata"), "merge", "-sparse", "-failure-mode=all",
             "-j", str(args.merge_jobs), "-o", str(profdata)] + [str(p) for p in profraws],
            check=True,
        )
    else:
        print(f"[merge] reuse existing {profdata}")

    # llvm-cov report -> text table. Columns per file:
    #   Filename  Regions MissedRegions Cover Functions MissedFunctions Executed
    #             Lines MissedLines Cover Branches MissedBranches Cover
    cmd = [llvm_tool("llvm-cov"), "report", *args.binary,
           f"--instr-profile={profdata}"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)

    rows = []
    total_lines = total_covered = 0
    for line in proc.stdout.splitlines():
        fields = line.split()
        if len(fields) < 13:
            continue
        # last 12 fields are numeric; filename is everything before them.
        num = fields[-12:]
        fname = " ".join(fields[:-12])
        if fname == "TOTAL":
            total_covered = int(num[-6]) - int(num[-5])
            total_lines = int(num[-6])
            continue
        if args.require and not all(s in fname for s in args.require):
            continue
        try:
            lines_total = int(num[-6])
            lines_missed = int(num[-5])
        except ValueError:
            continue
        rows.append({
            "file": fname,
            "lines_covered": lines_total - lines_missed,
            "lines_total": lines_total,
            "lines_pct": round((lines_total - lines_missed) / lines_total * 100, 2) if lines_total else 0.0,
        })

    rows.sort(key=lambda r: (-r["lines_covered"], r["file"]))
    cov = sum(r["lines_covered"] for r in rows)
    tot = sum(r["lines_total"] for r in rows)
    pct = (cov / tot * 100.0) if tot else 0.0

    summary = {
        "require": args.require,
        "binaries": args.binary,
        "profraw_files": len(profraws),
        "files_matched": len(rows),
        "lines_covered": cov,
        "lines_total": tot,
        "line_coverage_pct": round(pct, 2),
        "overall_lines_covered": total_covered,
        "overall_lines_total": total_lines,
        "overall_pct": round(total_covered / total_lines * 100, 2) if total_lines else 0.0,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "per_file.csv", "w") as f:
        f.write("lines_covered,lines_total,pct,file\n")
        for r in rows:
            f.write(f"{r['lines_covered']},{r['lines_total']},"
                    f"{r['lines_pct']:.2f},{r['file']}\n")

    print(f"\n[report] filter={args.require}")
    print(f"[report] files matched: {len(rows)}")
    print(f"[report] NATIVE LINE coverage: {cov}/{tot} = {pct:.2f}%")
    print(f"[report] OVERALL (all files): {total_covered}/{total_lines} = "
          f"{summary['overall_pct']:.2f}%")
    print(f"[report] summary -> {out_dir / 'summary.json'}")
    print(f"[report] per-file -> {out_dir / 'per_file.csv'}")


def os_cpu() -> int:
    import os
    return os.cpu_count() or 1


if __name__ == "__main__":
    main()
