"""
Scheduler: concurrent API-level processing.

Mirrors FlashFuzz's expmanager.py Scheduler class:
  - Fans out one "experiment" (API evolution) per worker
  - Runs in a thread pool
  - Collects results and cost reports
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .config import MAX_WORKERS, PT_DIR, TF_DIR
from .evolution import evolve_api, get_existing_apis
from .llm_client import get_llm_client


class Scheduler:
    """
    Manages concurrent API evolution runs.

    Usage:
        sched = Scheduler(num_parallel=3)
        sched.add_apis(["torch.add", "torch.mul"], "torch")
        sched.run_all()
    """

    def __init__(self, num_parallel: int = MAX_WORKERS):
        self.num_parallel = num_parallel
        self.tasks: list[tuple[str, str, dict]] = []  # (api_name, framework, kwargs)

    def add_api(self, api_name: str, framework: str, **kwargs):
        self.tasks.append((api_name, framework, kwargs))

    def add_apis(self, api_names: list[str], framework: str, **kwargs):
        for name in api_names:
            self.add_api(name, framework, **kwargs)

    def _run_one(self, api_name: str, framework: str, **kwargs):
        """Run evolution for a single API."""
        return evolve_api(api_name, framework, **kwargs)

    def run_all(self, skip_existing: bool = False
                ) -> list[dict]:
        """
        Execute all queued tasks.

        Args:
            skip_existing: If True, skip APIs that already have output directories.

        Returns:
            List of per-API result dicts.
        """
        to_run = list(self.tasks)

        if skip_existing:
            for framework in ("torch", "tensorflow"):
                existing = get_existing_apis(framework)
                filtered = []
                for api_name, fw, kwargs in to_run:
                    if fw == framework and api_name in existing:
                        print(f"  [SKIP] {api_name} — already exists")
                    else:
                        filtered.append((api_name, fw, kwargs))
                to_run = filtered

        if not to_run:
            print("No tasks to run.")
            return []

        results: list[dict] = []
        t_start = time.time()

        if self.num_parallel == 1:
            for i, (api_name, framework, kwargs) in enumerate(to_run):
                print(f"\n[{i+1}/{len(to_run)}] {api_name} ({framework})")
                try:
                    results.append(self._run_one(api_name, framework, **kwargs))
                except Exception as e:
                    print(f"  [FATAL] {api_name}: {e}")
                    results.append({
                        "api_name": api_name, "framework": framework,
                        "error": str(e),
                    })
        else:
            with ThreadPoolExecutor(max_workers=self.num_parallel) as executor:
                future_map = {
                    executor.submit(self._run_one, api_name, framework, **kwargs): (api_name, framework)
                    for api_name, framework, kwargs in to_run
                }
                for future in as_completed(future_map):
                    api_name, framework = future_map[future]
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        print(f"  [FATAL] {api_name}: {e}")
                        results.append({
                            "api_name": api_name, "framework": framework,
                            "error": str(e),
                        })

        elapsed = time.time() - t_start
        llm = get_llm_client()
        cost = llm.cost_summary()

        print(f"\n{'='*60}")
        print(f"  SCHEDULER COMPLETE")
        print(f"  Tasks: {len(to_run)}, Elapsed: {elapsed:.1f}s")
        print(f"  Tokens: {cost['tokens_in']} in / {cost['tokens_out']} out")
        print(f"  Cost: ${cost['cost_usd']:.4f}")
        print(f"{'='*60}")

        return results
