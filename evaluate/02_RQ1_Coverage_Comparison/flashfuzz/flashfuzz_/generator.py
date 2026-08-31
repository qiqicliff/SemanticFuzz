"""
Generator: API → Python test code.

Mirrors FlashFuzz's llm_gptoss.py and SF's step3_fuzz.py pattern:
  1. Retrieve the API signature / docstring (from torch inspect or JSONL seed data).
  2. Build a structured prompt emphasising dtype/rank/shape variety and edge cases.
  3. Call the coder LLM to produce a runnable Python test script.
  4. Clean the response and persist it.

Supports two seed-data sources:
  - pytorch_api_seed.jsonl: {api_name, init_code, constraints}
  - tf_api_seed.jsonl: {api_name, help_msg}
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from typing import Optional

from .config import GEN_ENDPOINT, TORCH_AVAILABLE, RESULT_DIR

# Framework-specific output root
def _out_dir(framework: str) -> str:
    return os.path.join(RESULT_DIR, "PT" if framework == "torch" else "TF")

from .llm_client import get_llm_client


# ---------------------------------------------------------------------------
# Docstring / API info
# ---------------------------------------------------------------------------

def _get_torch_docstring(api_name: str) -> Optional[str]:
    """Retrieve Python docstring for a torch API via inspect."""
    if not TORCH_AVAILABLE:
        return None
    try:
        import torch
    except ImportError:
        return None

    parts = api_name.split(".")
    if len(parts) < 2:
        return None

    try:
        obj = torch
        for p in parts:
            obj = getattr(obj, p)
    except AttributeError:
        try:
            obj = eval(api_name, {"torch": torch, "nn": torch.nn})
        except Exception:
            return None

    try:
        return inspect.getdoc(obj)
    except Exception:
        return None


def get_api_info(api_name: str, framework: str,
                 seed_data: Optional[dict] = None) -> dict:
    """
    Build API information dict from inspect + optional JSONL seed data.

    seed_data may contain:
      - init_code: initial test code snippet (torch)
      - constraints: parameter constraints (torch)
      - help_msg: full help message / docstring (TF)
    """
    result = {
        "api_name": api_name,
        "framework": framework,
        "docstring": None,
        "signature": None,
        "init_code": None,
        "constraints": None,
    }

    # Inject seed data
    if seed_data:
        result["init_code"] = seed_data.get("init_code")
        result["constraints"] = seed_data.get("constraints")
        help_msg = seed_data.get("help_msg")
        if help_msg:
            result["docstring"] = help_msg

    # For torch, also try inspect
    if framework == "torch":
        doc = _get_torch_docstring(api_name)
        if doc:
            result["docstring"] = doc
        try:
            import torch
            obj = torch
            for p in api_name.split("."):
                obj = getattr(obj, p)
            result["signature"] = str(inspect.signature(obj))
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def build_generation_prompt(
    api_name: str,
    framework: str,
    api_info: dict,
    *,
    generation: int = 0,
    coverage_feedback: Optional[str] = None,
    seed_example: Optional[str] = None,
) -> str:
    """
    Build the test-code generation prompt.

    FlashFuzz philosophy: explore dtype/rank/shape/edge-case diversity.
    As generation increases, the prompt tightens around uncovered features.
    """
    lib = {"torch": "torch", "tensorflow": "tensorflow"}.get(framework, framework)
    import_stmt = {
        "torch": "import torch",
        "tensorflow": "import tensorflow as tf\nimport numpy as np",
    }.get(framework, f"import {lib}")

    parts = [
        f"Generate a **Python test script** for the `{api_name}` API from `{lib}`.",
        "",
    ]

    docstring = api_info.get("docstring")
    signature = api_info.get("signature")
    init_code = api_info.get("init_code")
    constraints = api_info.get("constraints")

    if docstring:
        # Truncate very long docstrings (some TF help_msg are huge)
        doc = docstring[:3000]
        parts.append(f"## API Documentation\n```\n{doc}\n```\n")
    if signature:
        parts.append(f"## Signature\n`{signature}`\n")
    if constraints:
        parts.append(f"## Constraints\n{constraints}\n")
    if not docstring and not signature and not constraints:
        parts.append(
            f"## API Info\nNo docstring available. Use your knowledge of `{api_name}` "
            f"to generate reasonable test code.\n"
        )

    # Coverage feedback from previous generations
    if coverage_feedback:
        parts.append(
            f"## Coverage Feedback (gen {generation})\n"
            f"The previous generation missed these aspects:\n{coverage_feedback}\n"
            f"Please **explicitly cover the missing features** in your new test.\n"
        )

    # Seed example from JSONL init_code or FlashFuzz's existing harness
    example = seed_example or init_code
    if example:
        parts.append(
            f"## Reference Example\n```python\n{example}\n```\n"
            f"Use this as a style/skeleton reference (adapt, don't copy verbatim).\n"
        )

    parts.extend([
        "## Requirements",
        f"1. Start with `{import_stmt}`",
        "2. Generate a **self-contained, runnable** Python script",
        "3. Test the API with **diverse inputs**:",
        "   - Multiple dtypes (float32, float64, int32, int64, bool, etc.)",
        "   - Various tensor ranks (0-D scalar, 1-D, 2-D, 3-D, 4-D)",
        "   - Edge cases: empty tensors, large values, negative values, zero values",
        "   - If the API has multiple overloads (tensor-tensor, tensor-scalar, "
        "     in-place, out=), test ALL of them",
        "4. Wrap each test in try/except to keep the script running on failures",
        "5. Print a summary at the end: number of tests passed / failed",
        "6. Output **only Python code** (no markdown fences, no explanation)",
        "",
        "Generate the code now:",
    ])

    return "\n".join(parts)


def clean_code(text: str) -> str:
    """Extract Python code from an LLM response, stripping markdown fences."""
    m = re.search(r"```python\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*\n?(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    return text


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_test_code(
    api_name: str,
    framework: str,
    *,
    generation: int = 0,
    coverage_feedback: Optional[str] = None,
    seed_example: Optional[str] = None,
    seed_data: Optional[dict] = None,
) -> Optional[str]:
    """
    Generate one Python test script for an API.

    Args:
        api_name: e.g. "torch.add" or "tf.raw_ops.Add"
        framework: "torch" or "tensorflow"
        generation: current generation number (0-based)
        coverage_feedback: text describing coverage gaps from previous gen
        seed_example: reference code to guide generation
        seed_data: raw dict from JSONL (init_code, constraints, help_msg)

    Returns:
        Clean Python code string, or None on failure.
    """
    llm = get_llm_client()
    api_info = get_api_info(api_name, framework, seed_data=seed_data)

    prompt = build_generation_prompt(
        api_name, framework, api_info,
        generation=generation,
        coverage_feedback=coverage_feedback,
        seed_example=seed_example,
    )

    system_msg = (
        "You are a senior DL engineer specialising in test-code generation. "
        "You write concise, correct, runnable Python test scripts. "
        "Return ONLY the Python code — no markdown fences, no commentary."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(3):
        result = llm.chat(GEN_ENDPOINT, messages, max_tokens=4096, use_cache=(attempt == 0))
        if not result:
            time.sleep(1)
            continue
        code = clean_code(result)
        if code and len(code) > 50:
            return code
        time.sleep(1)

    return None


def save_test_code(code: str, api_name: str, framework: str,
                   generation: int, variant: int = 0) -> str:
    """Save generated test code to disk. Returns the file path."""
    out_dir = _out_dir(framework)
    safe_dir = api_name.replace("/", "_").replace(":", "_")
    api_dir = os.path.join(out_dir, safe_dir)
    os.makedirs(api_dir, exist_ok=True)

    safe_name = api_name.replace(".", "_").replace("/", "_").replace(":", "_")
    filename = f"{safe_name}_gen{generation}_v{variant}.py"
    filepath = os.path.join(api_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(code)
    return filepath


def save_metadata(metadata: dict, api_name: str, framework: str) -> str:
    """Save generation metadata as JSON."""
    out_dir = _out_dir(framework)
    safe_dir = api_name.replace("/", "_").replace(":", "_")
    api_dir = os.path.join(out_dir, safe_dir)
    os.makedirs(api_dir, exist_ok=True)
    filepath = os.path.join(api_dir, "metadata.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return filepath
