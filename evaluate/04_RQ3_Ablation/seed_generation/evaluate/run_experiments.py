#!/usr/bin/env python3
"""
Run all ablation experiments.

Experiment 1 (seed_ev): Seed program effectiveness
  - oneflow + paddle, 3 variants each (full, no_repair, no_semantics)
  - 100 APIs, 5 random runs, average

Experiment 2 (semantic_ev): Semantic ablation study
  - Based on experiment 1 groups, 5 semantic variants
  - Fitness-score (D+U-R) + line coverage

Usage:
    python -m evaluate.run_experiments [--small]
"""

import os, sys, json, time

# Ensure SF root in path
_sf_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _sf_root not in sys.path:
    sys.path.insert(0, _sf_root)

from main.logger import app_logger
from evaluate.config import SEED_EV_DIR, SEMANTIC_EV_DIR, N_APIS, N_REPEATS
from evaluate.seed_eval import run_seed_experiment, print_seed_report
from evaluate.semantic_eval import run_semantic_experiment, print_semantic_report


def main(small: bool = False):
    n_apis = 20 if small else N_APIS
    n_repeats = 2 if small else N_REPEATS

    app_logger.info(f"Starting experiments: n_apis={n_apis}, n_repeats={n_repeats}")
    t_start = time.time()

    # ===================================================================
    # Experiment 1: Seed Evaluation
    # ===================================================================
    app_logger.info("=" * 60)
    app_logger.info("EXPERIMENT 1: Seed Program Effectiveness")
    app_logger.info("=" * 60)

    seed_results = {}
    for lib in ["oneflow", "paddle"]:
        help_file = os.path.join(_sf_root, "main", "output", f"{lib}_help.jsonl")
        if not os.path.exists(help_file):
            app_logger.warning(f"Help file not found: {help_file}")
            continue

        for variant in ["full", "no_repair", "no_semantics"]:
            key = f"{lib}_{variant}"
            app_logger.info(f"\n[Exp1] {key}...")
            r = run_seed_experiment(lib, help_file, variant,
                                    n_apis=n_apis, n_repeats=n_repeats)
            seed_results[key] = r

            # Save intermediate
            with open(os.path.join(SEED_EV_DIR, f"{key}.json"), "w") as f:
                json.dump(r, f, ensure_ascii=False, indent=2)

    with open(os.path.join(SEED_EV_DIR, "all_results.json"), "w") as f:
        json.dump(seed_results, f, ensure_ascii=False, indent=2)

    print_seed_report(seed_results)

    # ===================================================================
    # Experiment 2: Semantic Ablation
    # ===================================================================
    app_logger.info("\n" + "=" * 60)
    app_logger.info("EXPERIMENT 2: Semantic Ablation Study")
    app_logger.info("=" * 60)

    semantic_results = {}
    variants = ["full", "no_constraint", "no_param", "no_func", "no_example"]

    for lib in ["oneflow", "paddle"]:
        help_file = os.path.join(_sf_root, "main", "output", f"{lib}_help.jsonl")
        if not os.path.exists(help_file):
            continue

        for variant in variants:
            key = f"{lib}_{variant}"
            app_logger.info(f"\n[Exp2] {key}...")
            r = run_semantic_experiment(lib, help_file, variant,
                                        n_apis=n_apis, n_repeats=n_repeats)
            semantic_results[key] = r

            with open(os.path.join(SEMANTIC_EV_DIR, f"{key}.json"), "w") as f:
                json.dump(r, f, ensure_ascii=False, indent=2)

    with open(os.path.join(SEMANTIC_EV_DIR, "all_results.json"), "w") as f:
        json.dump(semantic_results, f, ensure_ascii=False, indent=2)

    print_semantic_report(semantic_results)

    total_time = time.time() - t_start
    app_logger.info(f"\nAll experiments complete — {total_time:.0f}s")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--small", action="store_true", help="Small test run (20 APIs, 2 repeats)")
    args = p.parse_args()
    main(small=args.small)
