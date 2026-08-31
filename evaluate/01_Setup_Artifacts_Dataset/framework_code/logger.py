"""
Dual-channel logging: application log and statistics log.

- app_logger:  DEBUG/INFO/WARNING/ERROR for operational messages
- stats_logger: structured CSV-like records for timing, tokens, and cost
"""

import logging
import os
from datetime import datetime

from .config import LOG_DIR, ensure_directories

ensure_directories()

# ============================================================================
# Application logger
# ============================================================================

def _setup_app_logger() -> logging.Logger:
    logger = logging.getLogger("sf.app")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    # File handler — full debug
    fh = logging.FileHandler(os.path.join(LOG_DIR, "pipeline.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    ff = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(ff)
    logger.addHandler(fh)

    # Console handler — INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    cf = logging.Formatter(
        "[%(levelname)-5s] %(message)s"
    )
    ch.setFormatter(cf)
    logger.addHandler(ch)

    return logger


app_logger = _setup_app_logger()

# ============================================================================
# Statistics logger — structured, machine-parseable
# ============================================================================

class StatsLogger:
    """
    Writes one JSON record per line to `stats.jsonl`.
    Each record carries: timestamp, step, event, duration_sec, tokens_in,
    tokens_out, cost_usd, extra context.
    """

    def __init__(self):
        self._path = os.path.join(LOG_DIR, "stats.jsonl")

    def _write(self, record: dict):
        import json
        record["timestamp"] = datetime.now().isoformat()
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def step_start(self, step: str, total_items: int = 0):
        self._write({
            "step": step, "event": "start", "total_items": total_items,
        })
        app_logger.info("=" * 60)
        app_logger.info(f"Step '{step}' started — {total_items} items")

    def step_end(self, step: str, duration_sec: float, processed: int,
                 failed: int, tokens_in: int = 0, tokens_out: int = 0,
                 cost_usd: float = 0.0):
        self._write({
            "step": step, "event": "end",
            "duration_sec": round(duration_sec, 2),
            "processed": processed, "failed": failed,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "cost_usd": round(cost_usd, 6),
        })
        app_logger.info(
            f"Step '{step}' finished — {duration_sec:.1f}s, "
            f"processed={processed}, failed={failed}, "
            f"tokens_in={tokens_in}, tokens_out={tokens_out}, "
            f"cost=${cost_usd:.4f}"
        )

    def api_done(self, step: str, api_name: str, duration_sec: float,
                 success: bool, tokens_in: int = 0, tokens_out: int = 0,
                 cost_usd: float = 0.0, error: str = ""):
        self._write({
            "step": step, "event": "api_done", "api_name": api_name,
            "duration_sec": round(duration_sec, 2), "success": success,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "cost_usd": round(cost_usd, 6),
            "error": error,
        })

    def llm_call(self, step: str, endpoint: str, api_name: str,
                 tokens_in: int, tokens_out: int, cost_usd: float,
                 duration_sec: float, success: bool):
        self._write({
            "step": step, "event": "llm_call", "endpoint": endpoint,
            "api_name": api_name,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "cost_usd": round(cost_usd, 6),
            "duration_sec": round(duration_sec, 2),
            "success": success,
        })

    def resource(self, cpu_percent: float, memory_mb: float,
                 memory_percent: float):
        self._write({
            "event": "resource",
            "cpu_percent": round(cpu_percent, 1),
            "memory_mb": round(memory_mb, 1),
            "memory_percent": round(memory_percent, 1),
        })

    def pipeline_end(self, total_duration_sec: float, total_tokens_in: int,
                     total_tokens_out: int, total_cost_usd: float,
                     total_apis: int, success_apis: int):
        self._write({
            "event": "pipeline_end",
            "total_duration_sec": round(total_duration_sec, 2),
            "total_tokens_in": total_tokens_in,
            "total_tokens_out": total_tokens_out,
            "total_cost_usd": round(total_cost_usd, 6),
            "total_apis": total_apis,
            "success_apis": success_apis,
        })
        app_logger.info("=" * 60)
        app_logger.info("PIPELINE COMPLETE")
        app_logger.info(f"  Duration:  {total_duration_sec:.1f}s")
        app_logger.info(f"  APIs:      {success_apis}/{total_apis} succeeded")
        app_logger.info(f"  Tokens:    {total_tokens_in} in / {total_tokens_out} out")
        app_logger.info(f"  Cost:      ${total_cost_usd:.4f} USD")
        app_logger.info("=" * 60)


# Singleton
stats_logger = StatsLogger()
