#!/usr/bin/env python3
"""
run_cov.py - Collect C++ source-based (clang -fprofile-instr-generate) coverage
             for Python-level DL-library test programs.

How it works
------------
Each test program is a self-contained Python *snippet* (TitanFuzz/FreeFuzz style)
that assumes `import torch` / `import tensorflow as tf` is already done. We
prepend the standard preamble, write a wrapper, and run it as a fresh
subprocess against an *instrumented* build of the library (built with
-fprofile-instr-generate -fcoverage-mapping). The LLVM profiling runtime dumps
one .profraw per process; merge with llvm-profdata, then report with llvm-cov.

This is NOT coverage.py: it measures the C++ backend (aten native kernels,
tensorflow core kernels, ...), which Python line coverage misses.

Usage:
    python run_cov.py --lib torch \
        --python /path/to/venv/bin/python \
        --test-dir /path/to/titan/torch/valid \
        --out-dir /path/to/out \
        --workers 24 --timeout 60 \
        --limit 20            # optional: only run the first N tests (smoke)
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

# Standard preamble prepended to each bare snippet (matches cov2.py's config).
IMPORTS = {
    "torch": ["import torch", "import numpy as np"],
    "tensorflow": ["import tensorflow as tf", "from tensorflow import keras", "import numpy as np"],
    "tf": ["import tensorflow as tf", "from tensorflow import keras", "import numpy as np"],
}


def _run_with_timeout(argv, cwd, env, timeout):
    """Run argv as a subprocess. On timeout send SIGTERM (lets the LLVM
    profiling runtime flush its .profraw) then escalate to SIGKILL."""
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.terminate()  # SIGTERM -> __llvm_profile_write_file()
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()       # SIGKILL loses the profile, but the test is stuck
            proc.wait(timeout=5)
        return 124  # conventional "timeout" code


def run_one(test_path, lib, python_bin, out_dir, timeout):
    """Wrap + run a single snippet, capturing its .profraw under out_dir."""
    name = test_path.stem
    snippet = test_path.read_text()

    tmp = Path(tempfile.mkdtemp(prefix=f"cov_{name}_"))
    wrapper = tmp / "wrapper.py"
    try:
        wrapper.write_text("\n".join(IMPORTS[lib]) + "\n\n" + snippet + "\n")

        env = os.environ.copy()
        # One .profraw per test process; %p disambiguates if a test forks.
        env["LLVM_PROFILE_FILE"] = str(out_dir / f"{name}_%p.profraw")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        env.setdefault("TF_NUM_INTEROP_THREADS", "1")
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        env.setdefault("CUDA_VISIBLE_DEVICES", "")

        t0 = time.time()
        rc = _run_with_timeout([python_bin, str(wrapper)], str(tmp), env, timeout)
        dt = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    status = "ok" if rc == 0 else ("timeout" if rc == 124 else "fail")
    return {"name": name, "status": status, "rc": rc, "time": round(dt, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True, choices=["torch", "tensorflow", "tf"])
    ap.add_argument("--python", required=True, help="path to the instrumented venv's python")
    ap.add_argument("--test-dir", required=True, help="dir containing *.py test snippets")
    ap.add_argument("--out-dir", required=True, help="dir to write .profraw + results.json")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--limit", type=int, default=None, help="only run first N tests")
    args = ap.parse_args()

    test_dir = Path(args.test_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = sorted(test_dir.glob("*.py"))
    if args.limit:
        tests = tests[: args.limit]
    if not tests:
        print(f"No *.py tests found in {test_dir}")
        sys.exit(1)

    print(f"[run_cov] lib={args.lib} tests={len(tests)} workers={args.workers} "
          f"timeout={args.timeout}s")

    results = []
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, t, args.lib, args.python, out_dir, args.timeout)
                for t in tests]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                results.append({"name": "?", "status": "error", "rc": -1, "time": 0.0, "err": str(e)})
            if i % 100 == 0:
                ok = sum(1 for r in results if r["status"] == "ok")
                print(f"  [{i}/{len(tests)}] ok={ok} elapsed={time.time()-t_start:.0f}s")

    ok = sum(1 for r in results if r["status"] == "ok")
    timeout_n = sum(1 for r in results if r["status"] == "timeout")
    fail = sum(1 for r in results if r["status"] == "fail")
    profraw = len(list(out_dir.glob("*.profraw")))
    summary = {
        "lib": args.lib,
        "total": len(results), "ok": ok, "timeout": timeout_n, "fail": fail,
        "profraw_files": profraw,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump({"summary": summary, "per_test": results}, f, indent=1)

    print(f"[run_cov] DONE ok={ok} timeout={timeout_n} fail={fail} "
          f"profraw={profraw} elapsed={summary['elapsed_s']}s")
    print(f"[run_cov] results -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
