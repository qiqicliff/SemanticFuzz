#!/usr/bin/env python3
"""
flashfuzz_ — Coverage-guided Python test-code evolution for DL library APIs.

Usage:
    # Run PyTorch evolution
    python3 -m flashfuzz_.run --framework torch

    # Run TensorFlow evolution
    python3 -m flashfuzz_.run --framework tf

    # Run both
    python3 -m flashfuzz_.run --framework all

    # Small demo (2 APIs per framework, 2 gens — fast)
    python3 -m flashfuzz_.run --framework all --demo

    # Custom settings
    python3 -m flashfuzz_.run --framework torch --max-gens 4 --workers 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Ensure parent is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flashfuzz_.config import (
    MAX_GENERATIONS, MAX_WORKERS, SEED_COUNT_PER_API,
    COVERAGE_THRESHOLD, STAGNATION_LIMIT,
    TORCH_AVAILABLE, TF_AVAILABLE,
    TORCH_API_LIST, TF_API_LIST,
    PT_DIR, TF_DIR, LOG_DIR,
    ensure_directories,
)
from flashfuzz_.scheduler import Scheduler
from flashfuzz_.llm_client import get_llm_client


# ============================================================================
# Default API lists
# ============================================================================

# Covers diverse API types: unary, binary, reduction, shape, indexing, creation
DEFAULT_TORCH_APIS = [
    "torch.add",           # binary, scalar + tensor overloads
    "torch.matmul",        # matrix multiply, broadcasting
    "torch.reshape",       # view-like, shape manipulation
    "torch.softmax",       # reduction along dim
    "torch.cat",           # concatenation, dim handling
    "torch.stack",         # stacking, new dim creation
    "torch.mul",           # element-wise, in-place mul_
    "torch.mean",          # reduction with dim
]

DEFAULT_TF_APIS = [
    "tf.raw_ops.Add",      # binary element-wise
    "tf.raw_ops.MatMul",   # matrix multiply
    "tf.raw_ops.Reshape",  # shape manipulation
    "tf.raw_ops.Softmax",  # softmax activation
    "tf.raw_ops.ConcatV2", # concatenation
    "tf.raw_ops.Relu",     # element-wise activation
    "tf.raw_ops.Mul",      # element-wise multiply
    "tf.raw_ops.Mean",     # reduction
]

DEMO_TORCH_APIS = ["torch.add", "torch.matmul"]
DEMO_TF_APIS = ["tf.raw_ops.Add", "tf.raw_ops.MatMul"]


# ============================================================================
# CLI
# ============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="flashfuzz_ — Coverage-guided test-code evolution for DL APIs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 -m flashfuzz_.run --framework torch
  python3 -m flashfuzz_.run --framework all --demo
  python3 -m flashfuzz_.run --framework tf --max-gens 5 --workers 2
        """,
    )
    p.add_argument(
        "--framework", type=str, default="all",
        choices=["torch", "tf", "all"],
        help="Target DL framework (default: all)",
    )
    p.add_argument(
        "--demo", action="store_true",
        help="Quick demo: 2 APIs × 2 gens per framework",
    )
    p.add_argument(
        "--apis", nargs="*", type=str, default=None,
        help="Custom API list (space-separated, e.g. torch.add torch.mul)",
    )
    p.add_argument(
        "--api-file", type=str, default=None,
        help="Path to a file with one API per line",
    )
    p.add_argument(
        "--max-gens", type=int, default=MAX_GENERATIONS,
        help=f"Max generations per API (default: {MAX_GENERATIONS})",
    )
    p.add_argument(
        "--workers", type=int, default=MAX_WORKERS,
        help=f"Concurrent API-level workers (default: {MAX_WORKERS})",
    )
    p.add_argument(
        "--seeds", type=int, default=SEED_COUNT_PER_API,
        help=f"Test variants per generation (default: {SEED_COUNT_PER_API})",
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="Skip APIs with existing output directories",
    )
    p.add_argument(
        "--no-exec", action="store_true",
        help="Skip real test execution (evaluate statically + LLM critic only)",
    )
    return p.parse_args()


def load_api_list(args: argparse.Namespace) -> list[tuple[str, str]]:
    """
    Resolve which APIs to process. Returns list of (api_name, framework).
    """
    tasks: list[tuple[str, str]] = []

    # Custom API list (command line or file)
    if args.apis:
        for name in args.apis:
            fw = "torch" if name.startswith("torch") else "tensorflow"
            tasks.append((name, fw))
        return tasks

    if args.api_file:
        with open(args.api_file, "r") as f:
            for line in f:
                name = line.strip()
                if name:
                    fw = "torch" if name.startswith("torch") else "tensorflow"
                    tasks.append((name, fw))
        return tasks

    # Default lists
    if args.demo:
        if args.framework in ("torch", "all"):
            tasks.extend((a, "torch") for a in DEMO_TORCH_APIS)
        if args.framework in ("tf", "all"):
            tasks.extend((a, "tensorflow") for a in DEMO_TF_APIS)
        return tasks

    if args.framework in ("torch", "all"):
        tasks.extend((a, "torch") for a in DEFAULT_TORCH_APIS)
    if args.framework in ("tf", "all"):
        tasks.extend((a, "tensorflow") for a in DEFAULT_TF_APIS)

    return tasks


def main() -> None:
    args = parse_args()

    ensure_directories()

    tasks = load_api_list(args)
    if not tasks:
        print("No APIs to process. Use --apis, --api-file, or --framework.")
        return

    # Environment info
    print(f"{'='*60}")
    print(f"  flashfuzz_ v0.1.0")
    print(f"  torch available: {TORCH_AVAILABLE}")
    print(f"  tensorflow available: {TF_AVAILABLE}")
    print(f"  APIs to evolve: {len(tasks)}")
    print(f"  Generations: {args.max_gens} × {args.seeds} variants")
    print(f"  Workers: {args.workers}")
    print(f"  Output: PT/ → {PT_DIR}")
    print(f"          TF/ → {TF_DIR}")
    if args.no_exec:
        print(f"  Execution: DISABLED (static + critic only)")
    print(f"{'='*60}")

    total_start = time.time()

    # Feed tasks to scheduler
    sched = Scheduler(num_parallel=args.workers)
    for api_name, framework in tasks:
        sched.add_api(
            api_name, framework,
            max_generations=args.max_gens,
            seed_count=args.seeds,
        )

    results = sched.run_all(skip_existing=args.skip_existing)

    # Summary
    total_elapsed = time.time() - total_start
    llm = get_llm_client()
    cost = llm.cost_summary()

    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY")
    print(f"  Processed: {len(results)} APIs")
    print(f"  Total time: {total_elapsed:.1f}s "
          f"({total_elapsed/60:.1f}m)")
    print(f"  Total tokens: {cost['tokens_in']} in / {cost['tokens_out']} out")
    print(f"  Estimated cost: ${cost['cost_usd']:.4f}")

    # Per-API best scores
    print(f"\n  Best scores:")
    for r in sorted(results, key=lambda x: x.get("best_score", 0), reverse=True):
        score = r.get("best_score", 0)
        gen = r.get("best_generation", -1)
        name = r.get("api_name", "?")
        err = r.get("error", "")
        if err:
            print(f"    {name}: ERROR — {err}")
        else:
            print(f"    {name}: score={score:.3f} @ gen{gen}")

    # Output directories
    for dirpath, label in [(PT_DIR, "PyTorch"), (TF_DIR, "TensorFlow")]:
        if os.path.isdir(dirpath):
            count = len([
                d for d in os.listdir(dirpath)
                if os.path.isdir(os.path.join(dirpath, d))
            ])
            print(f"\n  {label} tests: {dirpath} ({count} APIs)")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
