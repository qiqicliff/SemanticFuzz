"""
Orchestrator for the controlled hallucination experiment.

Pipeline: generate -> classify (execute + annotate) -> stats.

Usage (from SF_ROOT):
    python -m evaluate.hallucination.new0823.run_all --libs pt tf
    python -m evaluate.hallucination.new0823.run_all --libs pt --smoke 5   # smoke test
"""

import argparse
import sys

from . import generate
from . import classify
from . import stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--libs", nargs="*", default=["pt", "tf"])
    p.add_argument("--runs", type=int, nargs="*", default=None)
    p.add_argument("--smoke", type=int, default=0, help="limit to N APIs (smoke test)")
    p.add_argument("--skip-gen", action="store_true")
    p.add_argument("--skip-cls", action="store_true")
    args = p.parse_args()

    # Smoke mode: temporarily cap API count + runs + subset.
    if args.smoke:
        orig_n = generate.config.N_APIS
        orig_runs = generate.config.N_RUNS
        generate.config.N_RUNS = 1
        classify.config.N_RUNS = 1
        generate.config.SUBSET_Z = 0
        # patch load_apis to return first N APIs
        _load = generate.load_apis
        def _load_smoke(lib):
            return _load(lib)[:args.smoke]
        generate.load_apis = _load_smoke

    if not args.skip_gen:
        generate.generate_all(args.libs, args.runs if args.runs else [0] if args.smoke else None)
    if not args.skip_cls:
        classify.classify_all(args.libs, args.runs if args.runs else [0] if args.smoke else None)

    runs = args.runs if args.runs else ([0] if args.smoke else None)
    stats.main(args.libs, runs)


if __name__ == "__main__":
    main()
