"""
Evaluator: coverage-feedback signal for test-code evolution.

FlashFuzz's core insight is that coverage feedback drives input mutation.
Since we cannot compile+run libFuzzer in this environment, we simulate a
coverage-feedback signal by combining:

  1. **Real execution**    — subprocess run the Python test, capture pass/fail/errors
  2. **Static analysis**   — count distinct dtypes, ranks, API overloads, edge cases
  3. **LLM critic**        — analyse the code for missing coverage dimensions

The output is a structured CoverageReport and a natural-language feedback
string that the generator consumes in the next generation.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Optional

from .config import CRITIC_ENDPOINT, TORCH_AVAILABLE, TF_AVAILABLE, RESULT_DIR, PT_DIR, TF_DIR
from .llm_client import get_llm_client

# ============================================================================
# CoverageReport dataclass
# ============================================================================

class CoverageReport:
    """Structured coverage-feedback report for one test script."""

    def __init__(self):
        # Execution
        self.executable: bool = False
        self.exit_code: int = -1
        self.stdout: str = ""
        self.stderr: str = ""
        self.runtime_errors: list[str] = []

        # Static features
        self.static: dict = {}          # dtype, rank, overload, edge-case counts

        # LLM critic
        self.critic_raw: str = ""       # raw LLM coverage analysis
        self.critic_score: float = 0.0  # 0-1 coverage score
        self.missing_features: list[str] = []

        # Composite
        self.composite_score: float = 0.0  # weighted composite score
        self.feedback_text: str = ""       # NL feedback for the next generation

    def to_dict(self) -> dict:
        return {
            "executable": self.executable,
            "exit_code": self.exit_code,
            "runtime_errors": self.runtime_errors,
            "static_features": self.static,
            "critic_score": self.critic_score,
            "missing_features": self.missing_features,
            "composite_score": self.composite_score,
            "feedback_text": self.feedback_text,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CoverageReport":
        r = cls()
        r.executable = d.get("executable", False)
        r.exit_code = d.get("exit_code", -1)
        r.runtime_errors = d.get("runtime_errors", [])
        r.static = d.get("static_features", {})
        r.critic_score = d.get("critic_score", 0.0)
        r.missing_features = d.get("missing_features", [])
        r.composite_score = d.get("composite_score", 0.0)
        r.feedback_text = d.get("feedback_text", "")
        return r


# ============================================================================
# Real execution
# ============================================================================

def execute_test(code: str, api_name: str, framework: str,
                 timeout: int = 30) -> dict:
    """
    Run a generated Python test script in a subprocess.

    Only actually executed when the framework library is importable.
    For TF (not installed), returns a placeholder.
    """
    result = {
        "executable": False,
        "exit_code": -1,
        "stdout": "",
        "stderr": "",
        "runtime_errors": [],
    }

    lib_available = (framework == "torch" and TORCH_AVAILABLE) or \
                    (framework == "tensorflow" and TF_AVAILABLE)

    if not lib_available:
        result["stderr"] = f"[{framework} not installed — execution skipped]"
        result["executable"] = None  # indeterminate
        return result

    # Write code to temp file
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        tmp_path = f.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True, timeout=timeout,
        )
        result["executable"] = True
        result["exit_code"] = proc.returncode
        result["stdout"] = proc.stdout[:10000]
        result["stderr"] = proc.stderr[:10000]

        # Parse errors from stderr
        for line in proc.stderr.split("\n"):
            if "Error" in line or "Traceback" in line or "Exception" in line:
                result["runtime_errors"].append(line.strip())

        # Also check stdout for error patterns
        for line in proc.stdout.split("\n"):
            if "FAIL" in line or "ERROR" in line:
                result["runtime_errors"].append(line.strip())

    except subprocess.TimeoutExpired:
        result["runtime_errors"].append(f"Timeout after {timeout}s")
        result["stderr"] = f"Timeout after {timeout}s"
    except Exception as e:
        result["runtime_errors"].append(str(e))
        result["stderr"] = str(e)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return result


# ============================================================================
# Static feature analysis (AST-based)
# ============================================================================

# Known dtype strings to search for in test code
_DTYPES = [
    "float32", "float64", "float16", "bfloat16",
    "int32", "int64", "int16", "int8", "uint8",
    "bool", "complex64", "complex128",
    "torch.float32", "torch.float64", "torch.float16",
    "torch.int32", "torch.int64", "torch.bool",
    "tf.float32", "tf.float64", "tf.int32", "tf.int64", "tf.bool",
]

_SHAPE_PATTERNS = [
    "empty(", "zeros(", "ones(", "randn(", "rand(",
    "tensor(", "arange(", "full(",
    "torch.empty", "torch.zeros", "torch.ones", "torch.randn",
    "torch.tensor", "torch.arange", "torch.full",
    "tf.zeros", "tf.ones", "tf.random", "tf.constant",
]

_EDGE_CASES = [
    "empty", "0", "zero", "scalar",
    "negative", "large", "nan", "inf",
    "broadcast", "stride", "transpose",
]

_API_OVERLOAD_PATTERNS = [
    ".add_(", ".mul_(", ".sub_(",  # in-place
    "_out(", "out=",                # out variant
    "tensor-tensor", "tensor-scalar",
]


def extract_static_features(code: str, api_name: str) -> dict:
    """Extract coverage-relevant static features from test code."""

    features = {
        "dtype_count": 0,
        "dtypes_found": [],
        "shape_count": 0,
        "rank_variety": set(),
        "overload_count": 0,
        "edge_case_count": 0,
        "api_call_count": 0,
        "unique_assert_types": 0,
        "lines": len(code.split("\n")),
        "characters": len(code),
    }

    code_lower = code.lower()

    # Dtypes
    for dt in _DTYPES:
        if dt.lower() in code_lower:
            features["dtypes_found"].append(dt)
    features["dtype_count"] = len(features["dtypes_found"])

    # Shape generation (proxy for rank variety)
    features["shape_count"] = sum(
        1 for p in _SHAPE_PATTERNS if p.lower() in code_lower
    )

    # Try to detect different ranks from tensor shapes
    import re
    # Match torch.tensor([...]) or tf.constant([...]) to count nesting depth
    rank_matches = re.findall(r'\[([0-9,\s]*)\]', code)
    for m in rank_matches:
        depth = m.count(',') + 1 if m.strip() else 0
        features["rank_variety"].add(min(depth, 4))  # cap at 4
    # Also look for explicit shape patterns like (3,), (3,3), (2,3,4)
    shape_matches = re.findall(r'\((\d+(?:,\s*\d+)*)\)', code)
    for m in shape_matches:
        dims = len(m.split(","))
        features["rank_variety"].add(max(0, dims))
    features["rank_variety"] = sorted(features["rank_variety"])

    # Overload types
    features["overload_count"] = sum(
        1 for p in _API_OVERLOAD_PATTERNS if p.lower() in code_lower
    )

    # Edge cases
    features["edge_case_count"] = sum(
        1 for e in _EDGE_CASES if e.lower() in code_lower
    )

    # API call count (how many times the target API is referenced)
    short_name = api_name.split(".")[-1]
    features["api_call_count"] = len(
        re.findall(re.escape(short_name) + r'\s*\(', code)
    )

    # Assert variety
    features["unique_assert_types"] = len(
        re.findall(r'(assert|unittest|torch\.testing|np\.testing)', code)
    )

    return features


# ============================================================================
# LLM coverage critic
# ============================================================================

_CRITIC_PROMPT = """You are a test-coverage critic for Deep Learning APIs.
Analyse the following Python test code for `{api_name}` ({framework}) and
identify what is MISSING from a coverage standpoint.

Consider:
1. **Dtype diversity**: which data types are tested? which are missing?
2. **Rank/shape variety**: 0-D scalar? 1-D vector? 2-D matrix? 3-D+? empty tensor?
3. **API overloads**: tensor-tensor? tensor-scalar? in-place? out= variant?
4. **Edge cases**: extreme values, NaN/Inf, broadcasting, zero-sized tensors
5. **Error paths**: does the test verify expected failures?

Test code:
```python
{code}
```

Respond with a JSON object:
```json
{{
  "score": 0.0,          // 0-1 overall coverage score
  "strengths": ["..."],  // what the test covers well
  "gaps": ["..."],       // what is missing / under-tested
  "suggestions": ["..."] // specific improvements for next generation
}}
```

Return ONLY the JSON object, no other text."""


def run_critic(code: str, api_name: str, framework: str) -> dict:
    """Ask the LLM critic to evaluate code coverage."""
    llm = get_llm_client()
    prompt = _CRITIC_PROMPT.format(api_name=api_name, framework=framework, code=code)
    messages = [{"role": "user", "content": prompt}]

    result = llm.chat(CRITIC_ENDPOINT, messages, max_tokens=1024, use_cache=True)
    if not result:
        return {"score": 0.0, "strengths": [], "gaps": ["LLM critic failed"],
                "suggestions": []}

    # Extract JSON
    import re
    m = re.search(r'\{.*\}', result, re.DOTALL)
    if not m:
        return {"score": 0.0, "strengths": [], "gaps": [result[:500]],
                "suggestions": []}

    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return {"score": 0.0, "strengths": [], "gaps": ["JSON parse error"],
                "suggestions": []}


# ============================================================================
# Composite evaluation
# ============================================================================

def evaluate(
    code: str,
    api_name: str,
    framework: str,
    *,
    run_execution: bool = True,
    skip_critic: bool = False,
) -> CoverageReport:
    """
    Full evaluation pipeline: execution → static analysis → LLM critic → composite.

    Returns a CoverageReport with all signals aggregated.
    """
    report = CoverageReport()

    # 1. Real execution
    if run_execution:
        exec_result = execute_test(code, api_name, framework)
        report.executable = exec_result["executable"]
        report.exit_code = exec_result["exit_code"]
        report.stdout = exec_result["stdout"]
        report.stderr = exec_result["stderr"]
        report.runtime_errors = exec_result["runtime_errors"]

    # 2. Static analysis
    report.static = extract_static_features(code, api_name)

    # 3. LLM critic (can be skipped for fast gen0)
    if skip_critic:
        critic = {"score": 0.5, "strengths": [], "gaps": [], "suggestions": []}
        report.critic_score = 0.5  # neutral score
        report.missing_features = []
    else:
        critic = run_critic(code, api_name, framework)
        report.critic_raw = json.dumps(critic)
        report.critic_score = critic.get("score", 0.0)
        report.missing_features = critic.get("suggestions", [])

    # 4. Composite score (weighted)
    exec_score = 0.0
    if report.executable is True:
        exec_score = 0.3 if report.exit_code == 0 else 0.1
    elif report.executable is None:
        exec_score = 0.2  # unknown (library not available)

    static_score = min(1.0, (
        report.static.get("dtype_count", 0) * 0.05 +
        len(report.static.get("rank_variety", [])) * 0.1 +
        report.static.get("overload_count", 0) * 0.08 +
        report.static.get("edge_case_count", 0) * 0.06 +
        report.static.get("api_call_count", 0) * 0.03
    ))

    if skip_critic:
        # Without critic, weight: 45% execution + 55% static
        report.composite_score = (
            0.45 * exec_score +
            0.55 * static_score
        )
    else:
        # Composite: 30% execution + 30% static + 40% critic
        report.composite_score = (
            0.30 * exec_score +
            0.30 * static_score +
            0.40 * report.critic_score
        )

    # 5. Generate NL feedback text
    feedback_parts = []
    gaps = critic.get("gaps", [])
    suggestions = critic.get("suggestions", [])

    if gaps:
        feedback_parts.append("Missing coverage: " + "; ".join(gaps[:5]))
    if suggestions:
        feedback_parts.append("Suggestions: " + "; ".join(suggestions[:5]))
    if report.runtime_errors:
        unique_errors = list(set(report.runtime_errors))[:3]
        feedback_parts.append("Runtime errors: " + "; ".join(unique_errors))

    report.feedback_text = "\n".join(feedback_parts) if feedback_parts else \
        "No significant coverage gaps identified."

    return report


def save_report(report: CoverageReport, api_name: str,
                framework: str, generation: int) -> str:
    """Save coverage report to disk. Returns file path."""
    out_dir = PT_DIR if framework == "torch" else TF_DIR
    api_dir = os.path.join(out_dir, api_name)
    os.makedirs(api_dir, exist_ok=True)

    safe_name = api_name.replace(".", "_")
    filepath = os.path.join(api_dir, f"coverage_gen{generation}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    return filepath
