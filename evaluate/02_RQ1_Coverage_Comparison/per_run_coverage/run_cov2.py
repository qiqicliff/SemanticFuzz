#!/usr/bin/env python3
"""
run_cov2.py - Batch C++ coverage runner for LARGE DL-fuzz datasets, with
              intermediate coverage records (e.g. every 1000 samples).

Why batching: a single .profraw is 150MB (torch) / 688MB (TF). A 50k-100k test
set would otherwise be many TB on disk. We run N tests, merge their .profraw
into a CUMULATIVE profdata, record the current kernel line-coverage %, then
delete the raw .profraw (keeping only the cumulative profdata). CPU + GPU memory
is released per-test via subprocess isolation (SIGTERM-then-SIGKILL on timeout).

Usage:
  python run_cov2.py --lib torch \
      --python /path/to/torch_venv/bin/python \
      --test-dir /path/to/seed/PT \
      --binary /path/to/libtorch_cpu.so --binary /path/to/libtorch_cuda.so \
      --require "aten/src/ATen/native" \
      --out-dir /path/to/out --batch-size 1000 --workers 12 --gpu
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

IMPORTS = {
    "torch": ["import torch", "import numpy as np"],
    "tensorflow": ["import tensorflow as tf", "import numpy as np"],
    "tf": ["import tensorflow as tf", "import numpy as np"],
}


def llvm_tool(name):
    p = shutil.which(name)
    if not p:
        sys.exit(f"'{name}' not on PATH")
    return p


def _run_with_timeout(argv, cwd, env, timeout):
    proc = subprocess.Popen(argv, cwd=cwd, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        return 124


def run_one(test_path, lib, python_bin, out_dir, timeout, wrap, gpu):
    name = test_path.stem
    tmp = Path(tempfile.mkdtemp(prefix=f"cov_{name}_"))
    target = tmp / "t.py"
    try:
        if wrap:
            target.write_text("\n".join(IMPORTS[lib]) + "\n\n" + test_path.read_text() + "\n")
        else:
            shutil.copy2(test_path, target)

        env = os.environ.copy()
        env["LLVM_PROFILE_FILE"] = str(out_dir / f"{name}_%p.profraw")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        env.setdefault("TF_NUM_INTEROP_THREADS", "1")
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""

        t0 = time.time()
        rc = _run_with_timeout([python_bin, str(target)], str(tmp), env, timeout)
        dt = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {"name": name, "status": "ok" if rc == 0 else ("timeout" if rc == 124 else "fail"),
            "rc": rc, "time": round(dt, 3)}


def kernel_coverage(profdata, binaries, require):
    """Return (covered, total) line coverage over files matching all `require` substrings."""
    cmd = [llvm_tool("llvm-cov"), "report", *binaries, f"--instr-profile={profdata}"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    cov = tot = 0
    for line in out.splitlines():
        f = line.split()
        if len(f) < 13:
            continue
        num = f[-12:]
        fname = " ".join(f[:-12])
        if require and not all(s in fname for s in require):
            continue
        try:
            total = int(num[-6]); missed = int(num[-5])
        except ValueError:
            continue
        cov += total - missed
        tot += total
    return cov, tot


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True, choices=["torch", "tensorflow", "tf"])
    ap.add_argument("--python", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--binary", action="append", required=True)
    ap.add_argument("--require", action="append", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--merge-jobs", type=int, default=16,
                    help="parallelism for the per-batch llvm-profdata merge "
                         "(higher=faster merge, more RAM; torch can use 24-48)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--gpu", action="store_true", help="do NOT blank CUDA_VISIBLE_DEVICES")
    ap.add_argument("--wrap", action="store_true", help="prepend imports (snippets); default runs file as-is")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1,
                    help="sample every K-th test (after sorting); representative "
                         "subsample across all API subdirs, e.g. 20 -> ~1/20 of files")
    args = ap.parse_args()

    test_dir = Path(args.test_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    # NOTE: use abspath (NOT resolve) for the python interpreter — the venv's
    # bin/python is a symlink to the base interpreter, and resolve() would
    # follow it, silently running the UNinstrumented base torch/tf instead of
    # the instrumented venv build.
    args.python = os.path.abspath(args.python)
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = sorted(test_dir.rglob("*.py"))
    if args.stride and args.stride > 1:
        tests = tests[:: args.stride]
    if args.limit:
        tests = tests[: args.limit]
    if not tests:
        sys.exit(f"No *.py under {test_dir}")

    profdata = out_dir / "cumulative.profdata"
    log_path = out_dir / "coverage_log.csv"
    profdata_tmp = out_dir / "cumulative.profdata.tmp"
    profraw_dir = out_dir / "profraw_batch"
    profraw_dir.mkdir(exist_ok=True)

    print(f"[run_cov2] lib={args.lib} tests={len(tests)} batch={args.batch_size} "
          f"workers={args.workers} gpu={args.gpu} wrap={args.wrap}", flush=True)

    batch_summary = {"total": 0, "ok": 0, "timeout": 0, "fail": 0}
    with open(log_path, "w") as log:
        log.write("batch_end,covered,total,pct\n")

    t_start = time.time()
    for bi in range(0, len(tests), args.batch_size):
        batch = tests[bi:bi + args.batch_size]
        # clear previous batch's raw profraw
        for p in profraw_dir.glob("*.profraw"):
            p.unlink()

        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, t, args.lib, args.python, profraw_dir,
                                args.timeout, args.wrap, args.gpu) for t in batch]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    results.append(fut.result())
                except Exception as e:  # noqa: BLE001
                    results.append({"name": "?", "status": "error", "rc": -1, "time": 0.0})
                if i % 100 == 0:
                    ok = sum(1 for r in results if r["status"] == "ok")
                    print(f"    batch progress: {i}/{len(batch)} done, ok={ok}, "
                          f"elapsed={time.time()-t_start:.0f}s", flush=True)

        for r in results:
            batch_summary["total"] += 1
            batch_summary[r["status"]] = batch_summary.get(r["status"], 0) + 1

        # merge batch into cumulative
        profraws = sorted(profraw_dir.glob("*.profraw"))
        if not profraws:
            continue
        if profdata.exists():
            merge_cmd = [llvm_tool("llvm-profdata"), "merge", "-sparse", "-failure-mode=all",
                         "-j", str(args.merge_jobs), profdata, *[str(p) for p in profraws], "-o", str(profdata_tmp)]
        else:
            merge_cmd = [llvm_tool("llvm-profdata"), "merge", "-sparse", "-failure-mode=all",
                         "-j", str(args.merge_jobs), *[str(p) for p in profraws], "-o", str(profdata_tmp)]
        subprocess.run(merge_cmd, check=True)
        os.replace(profdata_tmp, profdata)

        cov, tot = kernel_coverage(profdata, args.binary, args.require)
        pct = (cov / tot * 100.0) if tot else 0.0
        done = bi + len(batch)
        with open(log_path, "a") as log:
            log.write(f"{done},{cov},{tot},{pct:.2f}\n")
        print(f"  [{done}/{len(tests)}] kernel={cov}/{tot} ({pct:.2f}%) "
              f"ok={batch_summary['ok']} fail={batch_summary['fail']} "
              f"elapsed={time.time()-t_start:.0f}s", flush=True)

    # final cleanup: drop the last batch's raw .profraw (already merged)
    for p in profraw_dir.glob("*.profraw"):
        p.unlink()

    print(f"[run_cov2] DONE {json.dumps(batch_summary)}")
    print(f"[run_cov2] cumulative profdata -> {profdata}")
    print(f"[run_cov2] coverage log -> {log_path}")


if __name__ == "__main__":
    main()
