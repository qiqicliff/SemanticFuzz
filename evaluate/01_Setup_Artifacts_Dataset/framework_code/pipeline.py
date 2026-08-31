"""
Pipeline orchestrator — runs the three-step workflow sequentially.

Steps:
  1. help_msg  — collect API documentation via Python's help()
  2. partition — LLM-based semantic partitioning + pairwise combination
  3. fuzz      — LLM-based test code generation

Each step logs timing, token usage, and cost to the stats log.
Resource monitoring runs in the background throughout.
"""

import time
from typing import Optional

from .config import (
    DEFAULT_API_CSV, MAX_APIS, WORK_DIR,
    ensure_directories, get_lib_name,
)
from .llm_client import get_llm_client
from .logger import app_logger, stats_logger
from .resource_monitor import ResourceMonitor
from .step1_help_msg import run_step1
from .step2_partition import run_step2
from .step3_fuzz import run_step3


class Pipeline:
    """
    Orchestrates the three-step API fuzzing pipeline.

    Usage:
        pipeline = Pipeline(csv_path="path/to/apis.csv", max_apis=3)
        pipeline.run()
    """

    def __init__(
        self,
        csv_path: str = DEFAULT_API_CSV,
        output_dir: Optional[str] = None,
        max_apis: Optional[int] = MAX_APIS,
        skip_step1: bool = False,
        skip_step2: bool = False,
        skip_step3: bool = False,
    ):
        self.csv_path = csv_path
        self.output_dir = output_dir or WORK_DIR
        self.max_apis = max_apis
        self.skip_step1 = skip_step1
        self.skip_step2 = skip_step2
        self.skip_step3 = skip_step3
        self.lib_name = get_lib_name()

        ensure_directories()

        # Per-step accumulated stats
        self._step_files = {}
        self._step_stats = {}

    def run(self) -> dict:
        """
        Execute the full pipeline.

        Returns a summary dict with per-step statistics.
        """
        monitor = ResourceMonitor()
        monitor.start()

        pipeline_start = time.time()

        app_logger.info(f"{'=' * 60}")
        app_logger.info(f"Pipeline started")
        app_logger.info(f"  Library:   {self.lib_name}")
        app_logger.info(f"  CSV input: {self.csv_path}")
        app_logger.info(f"  Max APIs:  {self.max_apis or 'all'}")
        app_logger.info(f"  Output:    {self.output_dir}")
        app_logger.info(f"{'=' * 60}")

        # ================================================================
        # Step 1: Help message collection
        # ================================================================
        if not self.skip_step1:
            app_logger.info("\n" + "=" * 60)
            app_logger.info("STEP 1: Collecting API help messages")
            app_logger.info("=" * 60)
            step1_start = time.time()

            self._step_files["help"] = run_step1(
                csv_path=self.csv_path,
                output_dir=self.output_dir,
                max_apis=self.max_apis,
            )

            self._step_stats["step1"] = {
                "duration_sec": round(time.time() - step1_start, 2),
                "output_file": self._step_files["help"],
            }
        else:
            app_logger.info("Step 1 skipped (--skip-step1)")
            self._step_files["help"] = None

        # ================================================================
        # Step 2: Semantic partitioning
        # ================================================================
        if not self.skip_step2:
            app_logger.info("\n" + "=" * 60)
            app_logger.info("STEP 2: Semantic parameter partitioning")
            app_logger.info("=" * 60)

            llm = get_llm_client()
            llm.reset_tracker()
            step2_start = time.time()

            help_file = self._step_files.get("help")
            if not help_file or not self._step_files.get("help"):
                # Fallback: look for existing help file
                import os
                help_file = os.path.join(self.output_dir, f"{self.lib_name}_help.jsonl")
                if not os.path.exists(help_file):
                    raise FileNotFoundError(
                        f"Help file not found: {help_file}. Run Step 1 first."
                    )

            self._step_files["partition"] = run_step2(
                help_file=help_file,
                output_dir=self.output_dir,
            )

            cost = llm.cost_summary()
            self._step_stats["step2"] = {
                "duration_sec": round(time.time() - step2_start, 2),
                "output_file": self._step_files["partition"],
                **cost,
            }
        else:
            app_logger.info("Step 2 skipped (--skip-step2)")
            self._step_files["partition"] = None

        # ================================================================
        # Step 3: Test code generation
        # ================================================================
        if not self.skip_step3:
            app_logger.info("\n" + "=" * 60)
            app_logger.info("STEP 3: Generating test code")
            app_logger.info("=" * 60)

            llm = get_llm_client()
            llm.reset_tracker()
            step3_start = time.time()

            partition_file = self._step_files.get("partition")
            if not partition_file:
                import os
                partition_file = os.path.join(
                    self.output_dir, f"partition_{self.lib_name}.jsonl"
                )
                if not os.path.exists(partition_file):
                    raise FileNotFoundError(
                        f"Partition file not found: {partition_file}. Run Step 2 first."
                    )

            self._step_files["test_code"] = run_step3(
                partition_file=partition_file,
                output_dir=self.output_dir,
            )

            cost = llm.cost_summary()
            self._step_stats["step3"] = {
                "duration_sec": round(time.time() - step3_start, 2),
                "output_dir": self._step_files["test_code"],
                **cost,
            }
        else:
            app_logger.info("Step 3 skipped (--skip-step3)")

        # ================================================================
        # Final summary
        # ================================================================
        total_time = time.time() - pipeline_start

        # Aggregate all LLM costs
        total_tokens_in = sum(
            s.get("tokens_in", 0) for s in self._step_stats.values()
        )
        total_tokens_out = sum(
            s.get("tokens_out", 0) for s in self._step_stats.values()
        )
        total_cost = sum(
            s.get("cost_usd", 0) for s in self._step_stats.values()
        )

        resource_summary = monitor.stop()

        stats_logger.pipeline_end(
            total_duration_sec=total_time,
            total_tokens_in=total_tokens_in,
            total_tokens_out=total_tokens_out,
            total_cost_usd=total_cost,
            total_apis=self.max_apis or 0,
            success_apis=sum(
                1 for f in [
                    self._step_files.get("help"),
                    self._step_files.get("partition"),
                ] if f
            ),
        )

        summary = {
            "total_duration_sec": round(total_time, 2),
            "total_tokens_in": total_tokens_in,
            "total_tokens_out": total_tokens_out,
            "total_cost_usd": round(total_cost, 6),
            "peak_memory_mb": resource_summary.get("peak_memory_mb", 0),
            "peak_cpu_percent": resource_summary.get("peak_cpu_percent", 0),
            "steps": self._step_stats,
            "output_files": self._step_files,
        }

        app_logger.info(f"\n{'=' * 60}")
        app_logger.info("PIPELINE SUMMARY")
        app_logger.info(f"{'=' * 60}")
        app_logger.info(f"  Total time:     {total_time:.1f}s")
        app_logger.info(f"  Total tokens:   {total_tokens_in} in / {total_tokens_out} out")
        app_logger.info(f"  Total cost:     ${total_cost:.4f} USD")
        app_logger.info(f"  Peak memory:    {resource_summary.get('peak_memory_mb', 0):.0f} MB")
        app_logger.info(f"  Peak CPU:       {resource_summary.get('peak_cpu_percent', 0):.1f}%")
        app_logger.info(f"{'=' * 60}")

        return summary
