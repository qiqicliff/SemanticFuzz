"""
Step 1: Fetch API help messages from a deep-learning library.

Reads API names from a CSV file, dynamically imports each API, calls
Python's built-in `help()` to extract documentation, and writes results
to a JSONL file.

The logic mirrors get_help_msg.py but is refactored for clarity and
integration with the pipeline harness.
"""

import io
import json
import os
import sys
import time
from typing import Iterator, Optional, Tuple

from .config import STEP1_MIN_HELP_LENGTH, ensure_directories, get_lib_name
from .logger import app_logger, stats_logger


def read_api_names_from_csv(csv_path: str, max_apis: Optional[int] = None) -> list:
    """
    Read API names from the first column of a CSV file.

    Args:
        csv_path: Path to the CSV file.
        max_apis: Maximum number of APIs to read (None = all).

    Returns:
        List of API name strings.
    """
    apis = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # First column before comma
            parts = line.split(",")
            if parts:
                api_name = parts[0].strip()
                if api_name:
                    apis.append(api_name)
            if max_apis and len(apis) >= max_apis:
                break
    return apis


def import_module(api_name: str):
    """
    Dynamically import a module/object from a dotted path.

    Example: 'oneflow.nn.functional.relu' → oneflow.nn.functional.relu object
    """
    module = None
    for part in api_name.split("."):
        if module is None:
            module = __import__(part)
        else:
            try:
                module = getattr(module, part)
            except AttributeError:
                return None
    return module


def get_help_message(obj) -> str:
    """
    Capture the output of Python's help() for an object.

    Returns the help text as a string, or empty string on failure.
    """
    string_io = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = string_io
    try:
        help(obj)
    except Exception:
        return ""
    finally:
        sys.stdout = old_stdout
    return string_io.getvalue().replace("\x00", "")


def is_function_api(help_msg: str) -> bool:
    """Check if a help message describes a function (vs class/module)."""
    if not help_msg.strip():
        return False
    header = help_msg.split("\n")[0]
    return " function " in header


def process_api(api_name: str) -> Tuple[Optional[str], list]:
    """
    Process a single API: import it, get its help message.

    Returns:
        (help_msg_or_None, list_of_child_api_names)
        - If the API is a function with sufficient help, returns (help_msg, [])
        - If the API is a module/class, returns (None, [child_api_names])
        - On error, returns (None, [])
    """
    obj = import_module(api_name)
    if obj is None:
        app_logger.warning(f"[Step1] Cannot import: {api_name}")
        return None, []

    help_msg = get_help_message(obj)
    if not help_msg.strip():
        app_logger.warning(f"[Step1] Empty help for: {api_name}")
        return None, []

    if is_function_api(help_msg):
        if len(help_msg) >= STEP1_MIN_HELP_LENGTH:
            return help_msg, []
        else:
            app_logger.debug(f"[Step1] Help too short ({len(help_msg)} chars): {api_name}")
            return None, []
    else:
        # Module/class: explore sub-APIs
        try:
            api_list = dir(obj)
            prefix = api_name.split(".")[0]
            new_apis = [
                f"{api_name}.{a}"
                for a in api_list
                if not a.startswith("_") and a != prefix
            ]
            app_logger.info(
                f"[Step1] {api_name} is module/class, found {len(new_apis)} sub-APIs"
            )
            return None, new_apis
        except Exception as e:
            app_logger.warning(f"[Step1] Cannot list dir of {api_name}: {e}")
            return None, []


def run_step1(
    csv_path: str,
    output_dir: str,
    max_apis: Optional[int] = None,
) -> str:
    """
    Execute Step 1: collect API help messages.

    Args:
        csv_path: Path to CSV file with API names (column 1).
        output_dir: Directory for output files.
        max_apis: Limit number of API names from CSV.

    Returns:
        Path to the output JSONL file.
    """
    ensure_directories()
    lib_name = get_lib_name()
    output_file = os.path.join(output_dir, f"{lib_name}_help.jsonl")

    apis = read_api_names_from_csv(csv_path, max_apis)
    stats_logger.step_start("step1_help_msg", len(apis))
    app_logger.info(f"[Step1] Loaded {len(apis)} API names from {csv_path}")

    t_start = time.time()
    processed = 0
    failed = 0

    # Use a queue for BFS exploration of module APIs.
    # Each entry is (api_name, depth); depth 0 = root APIs from CSV.
    MAX_QUEUE_SIZE = 500  # safety limit to prevent explosion
    MAX_DEPTH = 1         # only go one level beyond the root APIs
    queue = [(name, 0) for name in apis]
    seen = set(apis)

    with open(output_file, "w", encoding="utf-8") as fout:
        while queue:
            if len(seen) > MAX_QUEUE_SIZE:
                app_logger.warning(
                    f"[Step1] Queue exceeded {MAX_QUEUE_SIZE} — truncating"
                )
                break
            api_name, depth = queue.pop(0)
            api_start = time.time()

            help_msg, children = process_api(api_name)
            elapsed = time.time() - api_start

            if help_msg:
                record = {"api_name": api_name, "help_msg": help_msg}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                processed += 1
                stats_logger.api_done(
                    step="step1_help_msg", api_name=api_name,
                    duration_sec=elapsed, success=True,
                )
                app_logger.info(f"[Step1] ✓ {api_name} ({len(help_msg)} chars)")
            else:
                failed += 1
                stats_logger.api_done(
                    step="step1_help_msg", api_name=api_name,
                    duration_sec=elapsed, success=False,
                    error="Not a function or import failed",
                )

            # Enqueue new children for exploration (respect depth limit)
            if depth < MAX_DEPTH:
                for child in children:
                    if child not in seen:
                        seen.add(child)
                        queue.append((child, depth + 1))

            # Progress update every 10 APIs
            if (processed + failed) % 10 == 0:
                app_logger.info(
                    f"[Step1] Progress: {processed} functions, "
                    f"{failed} non-functions/errors, {len(queue)} in queue"
                )

    total_time = time.time() - t_start
    stats_logger.step_end(
        "step1_help_msg", total_time, processed, failed
    )

    app_logger.info(
        f"[Step1] Complete — {processed} help messages → {output_file}"
    )
    return output_file
