#!/usr/bin/env python3
"""
Batch runner: read all APIs from SF/PT/pytorch_api_seed.jsonl and
SF/TF/tf_api_seed.jsonl, run the full flashfuzz_ pipeline (gen0 +
coverage-guided evolution for promising APIs), and save results to result/.

Uses LLM-simulated coverage feedback via the evaluator's critic.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flashfuzz_.config import (
    RESULT_DIR, PT_DIR, TF_DIR, CACHE_DIR, LOG_DIR,
    TORCH_SEED_FILE, TF_SEED_FILE,
    MAX_GENERATIONS, MAX_WORKERS, SEED_COUNT_PER_API,
    COVERAGE_THRESHOLD, STAGNATION_LIMIT, GEN1_MIN_SCORE,
    BATCH_LIMIT,
    TORCH_AVAILABLE, TF_AVAILABLE,
    ensure_directories,
)
from flashfuzz_.generator import generate_test_code, save_test_code, save_metadata, get_api_info
from flashfuzz_.evaluator import evaluate, save_report, CoverageReport
from flashfuzz_.llm_client import get_llm_client

# Checkpoint file
CHECKPOINT = os.path.join(RESULT_DIR, "checkpoint.json")

# ============================================================================
# JSONL loading
# ============================================================================

def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file, return list of dicts."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


# ============================================================================
# Checkpoint (resume support)
# ============================================================================

def load_checkpoint() -> set[str]:
    """Return set of API keys already processed."""
    if not os.path.exists(CHECKPOINT):
        return set()
    try:
        with open(CHECKPOINT, "r") as f:
            data = json.load(f)
        return set(data.get("done", []))
    except Exception:
        return set()


def save_checkpoint(done: set[str]) -> None:
    """Persist the set of completed API keys."""
    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    with open(CHECKPOINT, "w") as f:
        json.dump({"done": sorted(done), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f)


def api_key(api_name: str, framework: str) -> str:
    return f"{framework}:{api_name}"


# ============================================================================
# Per-API processing
# ============================================================================

def process_one_api(
    api_name: str,
    framework: str,
    seed_data: dict,
    *,
    max_generations: int = MAX_GENERATIONS,
    seed_count: int = SEED_COUNT_PER_API,
    coverage_threshold: float = COVERAGE_THRESHOLD,
    stagnation_limit: int = STAGNATION_LIMIT,
    fast_gen0: bool = True,
    skip_exec: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Full pipeline for one API from JSONL seed data.

    Strategy (mirrors FlashFuzz's coverage-gated fuzzing):
      1. Gen0: initial test code from JSONL seed (init_code/help_msg)
      2. Evaluate: real exec + static + LLM critic
      3. Gen1+: only if composite_score >= GEN1_MIN_SCORE
      4. Stop at plateau or MAX_GENERATIONS
    """
    t0 = time.time()
    out_dir = PT_DIR if framework == "torch" else TF_DIR

    result = {
        "api_name": api_name,
        "framework": framework,
        "generations": 0,
        "best_score": 0.0,
        "best_gen": 0,
        "gen0_score": 0.0,
        "evolved": False,
        "error": None,
    }

    try:
        # ---- Gen0: initial generation ----
        code = generate_test_code(
            api_name, framework,
            generation=0,
            seed_data=seed_data,
        )

        if not code:
            result["error"] = "gen0 LLM generation failed"
            return result

        # Save gen0
        save_test_code(code, api_name, framework, 0, 0)

        # Evaluate gen0
        report = evaluate(code, api_name, framework, run_execution=not skip_exec,
                         skip_critic=fast_gen0)
        save_report(report, api_name, framework, 0)

        result["generations"] = 1
        result["gen0_score"] = report.composite_score
        result["best_score"] = report.composite_score
        result["best_gen"] = 0

        # Save best
        best_path = os.path.join(out_dir, api_name.replace("/", "_").replace(":", "_"), "best.py")
        os.makedirs(os.path.dirname(best_path), exist_ok=True)
        with open(best_path, "w") as f:
            f.write(code)

        if verbose:
            status = "✓" if report.executable else ("?" if report.executable is None else "✗")
            print(f"  [{status}] gen0: composite={report.composite_score:.3f} "
                  f"critic={report.critic_score:.3f}")

        # ---- Decide whether to evolve ----
        # Read threshold from config at call time (allows runtime override)
        import flashfuzz_.config as _cfg
        _threshold = _cfg.GEN1_MIN_SCORE
        if report.composite_score < _threshold:
            if verbose:
                print(f"  [SKIP] gen0 score {report.composite_score:.3f} < {_threshold}, "
                      f"no evolution")
            result["evolved"] = False
            _save_metadata(result, api_name, framework)
            return result

        # ---- Multi-generation evolution ----
        result["evolved"] = True
        prev_best = report.composite_score
        stagnation = 0
        coverage_feedback = report.feedback_text

        for gen in range(1, max_generations):
            # Generate improved version with coverage feedback
            code = generate_test_code(
                api_name, framework,
                generation=gen,
                coverage_feedback=coverage_feedback,
                seed_data=seed_data,
            )

            if not code:
                if verbose:
                    print(f"  [FAIL] gen{gen}: generation returned empty")
                break

            save_test_code(code, api_name, framework, gen, 0)

            # Evaluate (always use full critic for evolution rounds)
            report = evaluate(code, api_name, framework, run_execution=not skip_exec,
                             skip_critic=False)
            save_report(report, api_name, framework, gen)

            result["generations"] = gen + 1

            if verbose:
                status = "✓" if report.executable else ("?" if report.executable is None else "✗")
                print(f"  [{status}] gen{gen}: composite={report.composite_score:.3f} "
                      f"critic={report.critic_score:.3f}")

            # Update best
            if report.composite_score > result["best_score"]:
                result["best_score"] = report.composite_score
                result["best_gen"] = gen
                best_path = os.path.join(out_dir, api_name.replace("/", "_").replace(":", "_"), "best.py")
                with open(best_path, "w") as f:
                    f.write(code)

            # Stagnation check
            gain = report.composite_score - prev_best
            if gain < coverage_threshold:
                stagnation += 1
                if stagnation >= stagnation_limit:
                    if verbose:
                        print(f"  [STOP] Coverage plateaued at gen{gen}")
                    break
            else:
                stagnation = 0

            prev_best = report.composite_score
            coverage_feedback = report.feedback_text

        _save_metadata(result, api_name, framework)

    except Exception as e:
        result["error"] = str(e)
        if verbose:
            traceback.print_exc()

    result["duration_sec"] = time.time() - t0
    return result


def _save_metadata(result: dict, api_name: str, framework: str) -> None:
    """Save per-API metadata to result dir."""
    out_dir = PT_DIR if framework == "torch" else TF_DIR
    safe_dir = api_name.replace("/", "_").replace(":", "_")
    api_dir = os.path.join(out_dir, safe_dir)
    os.makedirs(api_dir, exist_ok=True)
    with open(os.path.join(api_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


# ============================================================================
# Main batch driver
# ============================================================================

def build_task_list(
    torch_seed_file: str = TORCH_SEED_FILE,
    tf_seed_file: str = TF_SEED_FILE,
    limit: Optional[int] = BATCH_LIMIT,
    skip_existing: bool = True,
) -> list[tuple[str, str, dict]]:
    """
    Build the list of (api_name, framework, seed_data) tasks.
    """
    tasks: list[tuple[str, str, dict]] = []
    checkpoint = load_checkpoint()

    # Torch APIs
    if os.path.exists(torch_seed_file):
        entries = load_jsonl(torch_seed_file)
        for e in entries:
            name = e.get("api_name", "")
            if not name:
                continue
            key = api_key(name, "torch")
            if skip_existing and key in checkpoint:
                continue
            tasks.append((name, "torch", e))
        print(f"Loaded {len(entries)} torch APIs from {torch_seed_file}")
    else:
        print(f"[WARN] Torch seed file not found: {torch_seed_file}")

    # TF APIs
    if os.path.exists(tf_seed_file):
        entries = load_jsonl(tf_seed_file)
        for e in entries:
            name = e.get("api_name", "")
            if not name:
                continue
            key = api_key(name, "tensorflow")
            if skip_existing and key in checkpoint:
                continue
            tasks.append((name, "tensorflow", e))
        print(f"Loaded {len(entries)} TF APIs from {tf_seed_file}")
    else:
        print(f"[WARN] TF seed file not found: {tf_seed_file}")

    # Shuffle to mix torch/TF for better resource use
    import random
    random.seed(42)
    random.shuffle(tasks)

    if limit and len(tasks) > limit:
        tasks = tasks[:limit]
        print(f"Limited to {limit} APIs")

    print(f"Total tasks to process: {len(tasks)} "
          f"(skipped {len(checkpoint)} already in checkpoint)")
    return tasks


def run_batch(
    tasks: list[tuple[str, str, dict]],
    num_workers: int = MAX_WORKERS,
    fast_gen0: bool = True,
    skip_exec: bool = False,
) -> dict:
    """
    Run the full batch of API processing tasks concurrently.

    Returns summary stats.
    """
    total = len(tasks)
    if total == 0:
        print("No tasks to process.")
        return {}

    done: set[str] = load_checkpoint()
    results: list[dict] = []
    completed = 0
    lock = __import__('threading').Lock()

    t_start = time.time()
    gen0_scores: list[float] = []
    evolved_count = 0

    def process(task):
        nonlocal completed, gen0_scores, evolved_count
        api_name, framework, seed_data = task
        result = process_one_api(api_name, framework, seed_data,
                                fast_gen0=fast_gen0, skip_exec=skip_exec)

        with lock:
            completed += 1
            key = api_key(api_name, framework)
            done.add(key)
            results.append(result)

            if result.get("gen0_score", 0) > 0:
                gen0_scores.append(result["gen0_score"])
            if result.get("evolved"):
                evolved_count += 1

            # Save checkpoint periodically
            if completed % 20 == 0:
                save_checkpoint(done)

            elapsed = time.time() - t_start
            rate = completed / max(elapsed, 1)
            eta = (total - completed) / max(rate, 0.001)
            avg_score = sum(gen0_scores[-50:]) / max(len(gen0_scores[-50:]), 1) if gen0_scores else 0

            print(f"[{completed}/{total}] {api_name} "
                  f"gen0={result.get('gen0_score', 0):.3f} "
                  f"gens={result.get('generations', 0)} "
                  f"evolved={result.get('evolved', False)} "
                  f"| rate={rate:.1f}/s ETA={eta/60:.0f}m "
                  f"avg={avg_score:.2f}")

        return result

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process, t) for t in tasks]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"[FATAL] Worker failed: {e}")

    # Final checkpoint
    save_checkpoint(done)

    elapsed = time.time() - t_start
    llm = get_llm_client()
    cost = llm.cost_summary()

    # Summary stats
    summary = {
        "total": total,
        "completed": completed,
        "elapsed_sec": elapsed,
        "elapsed_min": elapsed / 60,
        "elapsed_hr": elapsed / 3600,
        "tokens_in": cost["tokens_in"],
        "tokens_out": cost["tokens_out"],
        "cost_usd": cost["cost_usd"],
        "gen0_mean": sum(gen0_scores) / len(gen0_scores) if gen0_scores else 0,
        "gen0_median": sorted(gen0_scores)[len(gen0_scores)//2] if gen0_scores else 0,
        "gen0_max": max(gen0_scores) if gen0_scores else 0,
        "gen0_count": len(gen0_scores),
        "evolved_count": evolved_count,
        "evolved_rate": evolved_count / max(completed, 1),
    }

    # Write summary
    summary_path = os.path.join(RESULT_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Also write per-API score list for easy analysis
    score_list = sorted(
        [{"api_name": r["api_name"], "framework": r["framework"],
          "score": r.get("best_score", 0), "generations": r.get("generations", 0),
          "evolved": r.get("evolved", False)}
         for r in results],
        key=lambda x: x["score"], reverse=True,
    )
    scores_path = os.path.join(RESULT_DIR, "scores.json")
    with open(scores_path, "w") as f:
        json.dump(score_list, f, ensure_ascii=False, indent=1)

    print(f"\n{'='*60}")
    print(f"  BATCH COMPLETE")
    print(f"  Total: {completed}/{total} APIs")
    print(f"  Time: {elapsed/60:.1f}m ({elapsed/3600:.1f}h)")
    print(f"  Gen0 mean: {summary['gen0_mean']:.3f} | median: {summary['gen0_median']:.3f}")
    print(f"  Evolved (gen1+): {evolved_count} ({summary['evolved_rate']:.1%})")
    print(f"  Tokens: {cost['tokens_in']} in / {cost['tokens_out']} out")
    print(f"  Cost: ${cost['cost_usd']:.4f}")
    print(f"  Results: {RESULT_DIR}")
    print(f"{'='*60}")

    return summary


# ============================================================================
# CLI
# ============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="flashfuzz_ batch runner — process all APIs from JSONL seed files",
    )
    p.add_argument("--torch-seed", type=str, default=TORCH_SEED_FILE,
                   help="Path to PyTorch JSONL seed file")
    p.add_argument("--tf-seed", type=str, default=TF_SEED_FILE,
                   help="Path to TensorFlow JSONL seed file")
    p.add_argument("--workers", type=int, default=MAX_WORKERS,
                   help=f"Concurrent workers (default: {MAX_WORKERS})")
    p.add_argument("--limit", type=int, default=BATCH_LIMIT,
                   help="Max APIs to process (default: all)")
    p.add_argument("--no-skip", action="store_true",
                   help="Don't skip already-processed APIs")
    p.add_argument("--reset", action="store_true",
                   help="Clear checkpoint and start fresh")
    p.add_argument("--no-evolve", action="store_true",
                   help="Gen0 only, skip multi-generation evolution")
    p.add_argument("--fast-gen0", action="store_true", default=True,
                   help="Skip LLM critic for gen0 (static+exec only) for speed")
    p.add_argument("--full-eval", action="store_true",
                   help="Use full LLM critic evaluation even for gen0")
    p.add_argument("--no-exec", action="store_true",
                   help="Skip subprocess test execution")
    p.add_argument("--verbose", action="store_true",
                   help="Per-API detailed output")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    # Reset checkpoint
    if args.reset and os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)
        print("Checkpoint reset.")

    print(f"{'='*60}")
    print(f"  flashfuzz_ batch runner")
    print(f"  torch: {TORCH_AVAILABLE}  |  tensorflow: {TF_AVAILABLE}")
    print(f"  Workers: {args.workers}")
    print(f"  Output: {RESULT_DIR}")
    print(f"  Checkpoint: {CHECKPOINT}")
    if args.no_evolve:
        print(f"  Mode: gen0 only (no evolution)")
    else:
        print(f"  Mode: gen0 + evolution (threshold: {GEN1_MIN_SCORE})")
    print(f"{'='*60}")

    tasks = build_task_list(
        torch_seed_file=args.torch_seed,
        tf_seed_file=args.tf_seed,
        limit=args.limit,
        skip_existing=not args.no_skip,
    )

    if args.no_evolve:
        # Override — just gen0 for everything
        import flashfuzz_.config as _cfg
        _cfg.GEN1_MIN_SCORE = 1.0  # effectively disable evolution

    fast_gen0 = not args.full_eval  # default: fast gen0

    summary = run_batch(tasks, num_workers=args.workers,
                        fast_gen0=fast_gen0, skip_exec=args.no_exec)

    # Print top results
    scores_file = os.path.join(RESULT_DIR, "scores.json")
    if os.path.exists(scores_file):
        with open(scores_file, "r") as f:
            top = json.load(f)[:20]
        print(f"\n  Top 20 APIs:")
        for i, r in enumerate(top):
            print(f"    {i+1:2d}. [{r['framework']:10s}] {r['api_name']:50s} "
                  f"score={r['score']:.3f} gens={r['generations']}")


if __name__ == "__main__":
    main()
