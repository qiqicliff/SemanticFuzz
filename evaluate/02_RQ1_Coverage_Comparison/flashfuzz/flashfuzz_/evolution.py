"""
Evolution engine: per-API coverage-guided test-code evolution loop.

Mirrors FlashFuzz's coverage-fuzzing strategy:
  - Generation 0: initial test code from API docstring
  - Evaluate → coverage report
  - Generation N: feed coverage gaps back to LLM → improved test code
  - Stop when: MAX_GENERATIONS reached OR coverage plateaus

The "coverage feedback" drives code mutation just as libFuzzer coverage
guides input mutation in the original FlashFuzz.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from .config import (
    MAX_GENERATIONS, SEED_COUNT_PER_API, COVERAGE_THRESHOLD, STAGNATION_LIMIT,
    RESULT_DIR, PT_DIR, TF_DIR, GEN1_MIN_SCORE,
)
from .generator import (
    generate_test_code, save_test_code, save_metadata,
    get_api_info,
)
from .evaluator import (
    evaluate, save_report, CoverageReport,
    execute_test,
)


def _short_name(api_name: str) -> str:
    return api_name.replace(".", "_").replace("/", "_")


def evolve_api(
    api_name: str,
    framework: str,
    *,
    max_generations: int = MAX_GENERATIONS,
    seed_count: int = SEED_COUNT_PER_API,
    coverage_threshold: float = COVERAGE_THRESHOLD,
    stagnation_limit: int = STAGNATION_LIMIT,
    verbose: bool = True,
) -> dict:
    """
    Coverage-guided evolution loop for a single API.

    Returns a summary dict:
        {api_name, framework, generations: [{gen, variants, best_score, ...}]}
    """
    out_dir = PT_DIR if framework == "torch" else TF_DIR

    if verbose:
        print(f"\n{'='*60}")
        print(f"  EVOLVING: {api_name} ({framework})")
        print(f"{'='*60}")

    api_info = get_api_info(api_name, framework)
    history: list[dict] = []

    best_score = 0.0
    best_code = None
    best_gen = -1
    stagnation = 0
    prev_best = 0.0

    for gen in range(max_generations):
        t0 = time.time()

        # Build coverage feedback from previous best
        coverage_feedback = None
        if gen > 0 and history:
            prev_report = history[-1].get("best_report")
            if prev_report:
                coverage_feedback = prev_report.get("feedback_text", "")

        # Generate SEED_COUNT_PER_API variants
        gen_results = []
        for v in range(seed_count):
            code = generate_test_code(
                api_name, framework,
                generation=gen,
                coverage_feedback=coverage_feedback,
            )
            if not code:
                if verbose:
                    print(f"  [FAIL] gen{gen} v{v}: LLM generation returned empty")
                continue

            # Save code
            filepath = save_test_code(code, api_name, framework, gen, v)

            # Evaluate
            report = evaluate(code, api_name, framework, run_execution=True)
            save_report(report, api_name, framework, gen)

            gen_results.append({
                "variant": v,
                "filepath": filepath,
                "composite_score": report.composite_score,
                "critic_score": report.critic_score,
                "static": report.static,
                "executable": report.executable,
                "exit_code": report.exit_code,
                "runtime_errors": report.runtime_errors[:5],
            })

            if verbose:
                status = "✓" if report.executable else ("?" if report.executable is None else "✗")
                print(
                    f"  [{status}] gen{gen} v{v}: composite={report.composite_score:.3f} "
                    f"critic={report.critic_score:.3f} static_dtypes={report.static.get('dtype_count', 0)}"
                )

        if not gen_results:
            print(f"  [WARN] No successful generations for gen{gen}, stopping")
            break

        # Pick best variant
        best_variant = max(gen_results, key=lambda r: r["composite_score"])
        gen_best_score = best_variant["composite_score"]

        # Load report for the best variant
        best_report = CoverageReport()
        report_path = os.path.join(
            out_dir, api_name, f"coverage_gen{gen}.json"
        )
        if os.path.exists(report_path):
            with open(report_path, "r") as f:
                best_report = CoverageReport.from_dict(json.load(f))

        gen_summary = {
            "generation": gen,
            "variants": len(gen_results),
            "best_score": gen_best_score,
            "best_variant": best_variant["variant"],
            "best_filepath": best_variant["filepath"],
            "best_report": best_report.to_dict(),
            "duration_sec": time.time() - t0,
        }
        history.append(gen_summary)

        # Track best overall
        if gen_best_score > best_score:
            best_score = gen_best_score
            best_gen = gen
            best_code = open(best_variant["filepath"], "r").read() \
                if os.path.exists(best_variant["filepath"]) else None
            with open(os.path.join(out_dir, api_name, "best.py"), "w") as f:
                if best_code:
                    f.write(best_code)

        # Stagnation check
        gain = gen_best_score - prev_best
        if gain < coverage_threshold:
            stagnation += 1
            if verbose:
                print(f"  stagnation={stagnation} (gain={gain:.4f} < {coverage_threshold})")
            if stagnation >= stagnation_limit:
                if verbose:
                    print(f"  [STOP] Coverage plateaued at gen{gen}")
                break
        else:
            stagnation = 0

        prev_best = gen_best_score

    # Save overall metadata
    metadata = {
        "api_name": api_name,
        "framework": framework,
        "best_score": best_score,
        "best_generation": best_gen,
        "total_generations": len(history),
        "generations": history,
    }
    save_metadata(metadata, api_name, framework)

    if verbose:
        print(f"  [DONE] {api_name}: best_score={best_score:.3f} at gen{best_gen} "
              f"({len(history)} gens)")

    return metadata


def get_existing_apis(framework: str) -> set[str]:
    """Get set of API names already present in the output directory."""
    out_dir = PT_DIR if framework == "torch" else TF_DIR
    if not os.path.exists(out_dir):
        return set()
    return set(
        d for d in os.listdir(out_dir)
        if os.path.isdir(os.path.join(out_dir, d))
    )
