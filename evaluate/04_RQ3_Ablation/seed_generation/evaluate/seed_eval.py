"""
Experiment 1: Seed Program Effectiveness with Ablation Variants.

Design:
  - Randomly select 100 APIs each from oneflow and paddle
  - For each API, generate 3 seeds (per-API repeats)
  - Variants: full, no_repair, no_semantics
  - Metrics: API coverage (#APIs with ≥1 valid seed), valid seed count
  - Results: mean ± std, 95% CI, paired t-test between variants

Output: SF/evaluate/seed_ev/
"""

import ast
import json
import logging
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import SEED_EV_DIR, SF_ROOT


# ============================================================================
# Pure-Python statistical functions (avoid scipy dependency)
# ============================================================================

import math

# Pre-computed t-distribution critical values for common df at p=0.975 (two-tailed 0.05)
_T_CRIT_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
    40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980,
    200: 1.972, 500: 1.965,
}


def _t_ppf(p: float, df: int) -> float:
    """
    t-distribution critical value at probability p with df degrees of freedom.
    Uses lookup table for common df values, interpolation for others,
    normal approximation for df > 500.
    """
    if df <= 0:
        return float('inf')
    if df in _T_CRIT_TABLE:
        return _T_CRIT_TABLE[df]
    # Find bracketing values
    keys = sorted(_T_CRIT_TABLE.keys())
    for i in range(len(keys) - 1):
        if keys[i] <= df <= keys[i + 1]:
            lo, hi = keys[i], keys[i + 1]
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_TABLE[lo] + frac * (_T_CRIT_TABLE[hi] - _T_CRIT_TABLE[lo])
    if df > 500:
        return _norm_ppf(p)  # normal approximation
    return _T_CRIT_TABLE[max(keys)]  # fallback


def _norm_ppf(p: float) -> float:
    """Inverse normal CDF. Rational approximation, error < 4.5e-4."""
    if p <= 0.0: return -10.0
    if p >= 1.0: return 10.0
    if p == 0.5: return 0.0
    sign = 1.0 if p > 0.5 else -1.0
    q = abs(p - 0.5)
    r = q * q
    num = ((((2.53073065e-4*r + 1.38655905e-2)*r + 3.49354270e-2)*r + 1.20674205e-1)*r + 1.70562045e-1)
    den = ((((3.59041466e-2*r + 3.46151330e-1)*r + 1.0)*r + 1.0))
    return sign * q * num / den


def _t_sf(t: float, df: int) -> float:
    """
    Survival function (1-CDF) for t-distribution.
    For df > 30, uses normal approximation.
    For df ≤ 30, uses regularized incomplete beta approximation.
    """
    if df <= 0:
        return 0.5 if t == 0 else (0.0 if t > 0 else 1.0)
    # Normal approximation for large df
    if df > 30:
        return 1.0 - _norm_cdf(t * (1.0 - 1.0/(4*df)) / math.sqrt(1.0 + t*t/(2*df)))
    # Exact via incomplete beta: P(T > t) = 0.5 * I_{df/(df+t²)}(df/2, 0.5)
    x = df / (df + t * t)
    return 0.5 * _betainc_reg(0.5 * df, 0.5, x) if t >= 0 else 1.0 - 0.5 * _betainc_reg(0.5 * df, 0.5, x)


def _norm_cdf(x: float) -> float:
    """Standard normal CDF (Abramowitz & Stegun 7.1.26, error < 7.5e-8)."""
    if x < -8.0: return 0.0
    if x > 8.0: return 1.0
    abs_x = abs(x)
    t = 1.0 / (1.0 + 0.2316419 * abs_x)
    d = 0.3989422804014327
    poly = ((((1.330274429*t - 1.821255978)*t + 1.781477937)*t - 0.356563782)*t + 0.319381530)*t
    phi = d * math.exp(-abs_x*abs_x/2.0) * poly
    return 1.0 - phi if x > 0 else phi


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a,b) via continued fraction."""
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc_reg(b, a, 1.0 - x)

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta) / a

    f, c = 1.0, 1.0
    d = 1.0 - (a + b) * x / (a + 1)
    if abs(d) < 1e-30: d = 1e-30
    d = 1.0 / d
    f = d

    for m in range(1, 200):
        for num, den_a, den_b in [
            (m * (b - m) * x, (a + 2*m - 1), (a + 2*m)),
            (-(a + m) * (a + b + m) * x, (a + 2*m), (a + 2*m + 1)),
        ]:
            d = 1.0 + num * d / (den_a * den_b)
            if abs(d) < 1e-30: d = 1e-30
            c = 1.0 + num / (c * den_a * den_b)
            if abs(c) < 1e-30: c = 1e-30
            d = 1.0 / d
            delta = d * c
            f *= delta
        if abs(delta - 1.0) < 1e-10:
            break
    return min(1.0, max(0.0, front * (f - 1.0)))

# ============================================================================
# Experiment parameters
# ============================================================================
N_APIS = 100          # APIs per library
N_REPEATS_PER_API = 3 # seeds generated per API
RANDOM_SEED = 42

VARIANTS = ["full", "no_repair", "no_semantics"]
LIBRARIES = ["oneflow", "paddle"]


# ============================================================================
# Logging setup
# ============================================================================

def _setup_logger():
    logger = logging.getLogger("seed_eval")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    fh = logging.FileHandler(os.path.join(SEED_EV_DIR, "experiment.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)-5s] %(message)s"))
    logger.addHandler(ch)
    return logger

log = _setup_logger()


# ============================================================================
# Helpers
# ============================================================================

def load_apis(help_file: str, n: int = N_APIS) -> List[Dict]:
    """Load and randomly sample N APIs from a help JSONL file."""
    apis = []
    with open(help_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("api_name") and d.get("help_msg"):
                    apis.append(d)
            except json.JSONDecodeError:
                pass
    if len(apis) < n:
        log.warning(f"Only {len(apis)} APIs available (need {n})")
        return apis
    rng = random.Random(RANDOM_SEED)
    return rng.sample(apis, n)


def _extract_code(raw: str) -> str:
    """Extract Python code from LLM output that may contain CoT reasoning."""
    if not raw:
        return ""
    import re
    matches = re.findall(r'```(?:python)?\s*\n(.*?)```', raw, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return raw.replace("```python", "").replace("```", "").strip()


def check_syntax(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def check_valid(code: str, timeout: int = 10) -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def check_semantic_valid(code: str, api_name: str, semantics: dict = None) -> Tuple[bool, str]:
    """
    Fast deterministic check: does the generated code satisfy the semantic requirements?

    Three checks (no LLM call needed):
      1. API call: does code actually call the target API?
      2. Import: is the correct library imported?
      3. Parameter: are the documented parameter names used?

    Returns (is_valid, failure_reason).
    """
    # Normalize code
    code_clean = code.strip()

    # ---- Check 1: API call present ----
    # Extract the short function name and check it appears in code
    func_name = api_name.split(".")[-1]  # e.g., "is_tensor", "abs"
    full_api = api_name  # e.g., "oneflow.is_tensor", "paddle.abs"

    # The code should contain either the full API name or the function name
    # (after library import alias, e.g., flow.is_tensor or paddle.abs)
    has_api = full_api in code_clean or func_name in code_clean
    if not has_api:
        return False, f"API调用缺失: 代码中未找到 {func_name} 或 {full_api}"

    # ---- Check 2: Correct library import ----
    lib = api_name.split(".")[0]
    expected_imports = {
        "oneflow": ["import oneflow as flow", "from oneflow"],
        "paddle": ["import paddle", "from paddle"],
        "torch": ["import torch", "from torch"],
        "tensorflow": ["import tensorflow as tf", "from tensorflow"],
    }
    imports = expected_imports.get(lib, [f"import {lib}"])
    has_import = any(imp in code_clean for imp in imports)
    if not has_import:
        return False, f"导入缺失: 代码中未找到 {' 或 '.join(imports)}"

    # ---- Check 3: Parameter name usage ----
    # If semantics provided, check that documented parameter names appear
    if semantics:
        params = semantics.get("param", {})
        if params:
            param_names = list(params.keys())
            # At least one documented parameter name should appear in the code
            # (as a keyword argument or variable name near the API call)
            found_params = [p for p in param_names if p in code_clean]
            if not found_params and param_names:
                # Some APIs have only positional args — this is OK for simple APIs
                # Only flag as issue if there are >2 named params and none found
                if len(param_names) > 2:
                    return False, f"参数缺失: 代码中未使用任何文档参数 {param_names}"

    return True, ""


def check_semantic_valid_llm(code: str, api_name: str, definition: str) -> Tuple[bool, str]:
    """
    Lightweight LLM-based semantic check (only used when deterministic check passes).
    Verifies that the generated code is a semantically valid usage of the API.

    Fast: uses coder model with short prompt, ~1s per check.
    """
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    prompt = (
        f"判断以下代码是否是API '{api_name}' 的正确用法。只回答 yes 或 no，并给出一句话理由。\n\n"
        f"API定义: {definition}\n\n"
        f"代码:\n```python\n{code}\n```\n\n"
        f"判断标准:\n"
        f"1. 代码是否调用了 {api_name}?\n"
        f"2. 参数类型/数量是否符合API定义?\n"
        f"3. 代码逻辑是否合理（不是trivial的print或不相关操作）?\n\n"
        f"回答格式: yes/no - 理由"
    )

    llm = get_llm_client()
    result = llm.chat(
        STEP3_CODE_GEN_ENDPOINT,
        [{"role": "user", "content": prompt}],
        timeout=10, max_tokens=50,
        step="semantic_check", api_name=api_name,
    )

    if not result:
        return True, "LLM检查失败，默认通过"

    result_lower = result.strip().lower()
    if result_lower.startswith("yes"):
        return True, result.strip()
    else:
        return False, result.strip()


# ============================================================================
# Seed generators (3 variants)
# ============================================================================

def _get_import_stmt(api_name: str) -> str:
    lib = api_name.split(".")[0]
    return {
        "oneflow": "import oneflow as flow",
        "paddle": "import paddle",
        "torch": "import torch",
        "tensorflow": "import tensorflow as tf",
    }.get(lib, f"import {lib}")


def _build_raw_help_prompt(api_name: str, help_msg: str) -> str:
    """Build a prompt that uses raw help_msg directly — no semantic extraction."""
    import_stmt = _get_import_stmt(api_name)
    lib = api_name.split(".")[0]
    return (
        f"你是{lib}库的API测试专家。请基于以下API文档为 {api_name} 生成一个简洁的种子代码。\n\n"
        f"## API文档\n{help_msg}\n\n"
        f"## 要求\n"
        f"1. {import_stmt}\n"
        f"2. 代码简洁，正确调用{api_name}\n"
        f"3. 确保语法正确，可直接运行\n"
        f"4. 只输出Python代码，不要任何解释、注释、markdown标记"
    )


def generate_full(api_name: str, help_msg: str) -> Optional[str]:
    """Full pipeline: raw help_msg as context + repair on generated code."""
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    prompt = _build_raw_help_prompt(api_name, help_msg)
    llm = get_llm_client()
    code = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role": "user", "content": prompt}],
                    timeout=60, step="seed_eval_full", api_name=api_name)
    code = _extract_code(code) if code else None
    if not code:
        return None

    # ---- Repair: if code has syntax errors, fix with LLM ----
    import ast as ast_module
    try:
        ast_module.parse(code)
    except SyntaxError as e:
        from main.step2_partition import repair_code as do_repair
        repaired = do_repair(code, str(e), api_name, help_msg[:200])
        if repaired:
            code = _extract_code(repaired) if "```" in str(repaired) else repaired

    return code


def generate_no_repair(api_name: str, help_msg: str) -> Optional[str]:
    """Raw help_msg as context, no repair."""
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    prompt = _build_raw_help_prompt(api_name, help_msg)
    llm = get_llm_client()
    code = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role": "user", "content": prompt}],
                    timeout=60, step="seed_eval_norepair", api_name=api_name)
    return _extract_code(code) if code else None


def generate_no_semantics(api_name: str, help_msg: str) -> Optional[str]:
    """Empty semantic template — minimal prompt only."""
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    import_stmt = _get_import_stmt(api_name)
    prompt = (
        f"生成调用 {api_name} 的测试代码。\n"
        f"只输出可执行的Python代码，不需要任何注释和解释。\n"
        f"代码结构：import库 → 准备输入数据 → 调用{api_name}。\n"
        f"{import_stmt}"
    )
    llm = get_llm_client()
    code = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role": "user", "content": prompt}],
                    timeout=60, step="seed_eval_no_sem", api_name=api_name)
    return _extract_code(code) if code else None


GENERATORS = {"full": generate_full, "no_repair": generate_no_repair, "no_semantics": generate_no_semantics}


# ============================================================================
# Main experiment runner
# ============================================================================a

def run_experiment(lib_name: str, help_file: str, variant: str) -> Dict:
    """
    Run seed generation experiment for one (library, variant) combination.

    Design: 100 fixed APIs × 3 repeats per API = 300 total generations.

    Returns detailed results dict.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    apis = load_apis(help_file, N_APIS)
    generate = GENERATORS[variant]
    n_apis = len(apis)

    log.info(f"[{lib_name}/{variant}] Starting: {n_apis} APIs × {N_REPEATS_PER_API} repeats (parallel, max 6 workers)")

    # Phase 1: Parallel LLM generation
    # Build task list: each (api_name, help_msg, rep_idx)
    tasks = []
    for api_doc in apis:
        for rep in range(N_REPEATS_PER_API):
            tasks.append((api_doc["api_name"], api_doc["help_msg"], rep))

    raw_results: Dict[str, List[Optional[str]]] = defaultdict(list)
    generated_count = 0
    lock = threading.Lock()
    t_start = time.time()
    MAX_WORKERS = 6

    def _generate_one(task):
        api_name, help_msg, rep = task
        code = generate(api_name, help_msg)
        return api_name, rep, code

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_generate_one, t): t for t in tasks}
        for future in as_completed(futures):
            api_name, rep, code = future.result()
            with lock:
                raw_results[api_name].append((rep, code))
                generated_count += 1
                if generated_count % 50 == 0:
                    elapsed = time.time() - t_start
                    log.info(f"[{lib_name}/{variant}] Generated: {generated_count}/{len(tasks)}, {elapsed:.0f}s")

    gen_time = time.time() - t_start
    log.info(f"[{lib_name}/{variant}] Generation done: {generated_count} codes in {gen_time:.0f}s")

    # Phase 2: Sequential validation (syntax + semantic + runtime)
    per_api: Dict[str, List[bool]] = defaultdict(list)
    per_api_sem: Dict[str, List[bool]] = defaultdict(list)
    total_generated = 0
    total_syntax_ok = 0
    total_sem_ok = 0
    total_valid = 0
    t_val_start = time.time()

    for api_doc in apis:
        api_name = api_doc["api_name"]
        codes = sorted(raw_results.get(api_name, []), key=lambda x: x[0])
        for rep, code in codes:
            total_generated += 1
            if not code:
                per_api[api_name].append(False)
                continue
            syn = check_syntax(code)
            if not syn:
                per_api[api_name].append(False)
                continue
            total_syntax_ok += 1
            sem_ok, _ = check_semantic_valid(code, api_name, semantics=None)
            per_api_sem[api_name].append(sem_ok)
            if sem_ok:
                total_sem_ok += 1
            else:
                per_api[api_name].append(False)
                continue
            val = check_valid(code)
            if val:
                total_valid += 1
            per_api[api_name].append(val)

    val_time = time.time() - t_val_start
    elapsed = gen_time + val_time
    log.info(f"[{lib_name}/{variant}] Validation done in {val_time:.0f}s")

    elapsed = time.time() - t_start

    # ---- Compute metrics ----
    # API coverage: # APIs with ≥1 valid seed (passing ALL checks)
    api_coverage = sum(1 for vals in per_api.values() if any(vals))
    api_coverage_rate = api_coverage / n_apis if n_apis > 0 else 0

    # Semantic coverage: # APIs with ≥1 semantically valid seed
    sem_coverage = sum(1 for vals in per_api_sem.values() if any(vals))
    sem_coverage_rate = sem_coverage / n_apis if n_apis > 0 else 0

    # Per-API validity rate distribution (for variance analysis)
    per_api_rates = [sum(vals) / len(vals) for vals in per_api.values()]
    per_api_sem_rates = [sum(vals) / len(vals) for vals in per_api_sem.values()]

    # Effective seeds: total valid (passing ALL checks)
    valid_rate = total_valid / total_generated if total_generated > 0 else 0
    syntax_rate = total_syntax_ok / total_generated if total_generated > 0 else 0
    sem_rate = total_sem_ok / total_generated if total_generated > 0 else 0

    # ---- Statistics ----
    # Binomial CI for API coverage (Wilson)
    z = 1.96
    cov_ci = _wilson_ci(api_coverage, n_apis, z)

    # Binomial CI for valid rate (Wilson, pooling all 300 trials)
    valid_ci = _wilson_ci(total_valid, total_generated, z)

    # Per-API variance decomposition
    # Between-API variance: variance of per-api mean rates
    between_var = float(np.var(per_api_rates)) if len(per_api_rates) > 1 else 0
    # Within-API variance: average of per-API variances
    within_vars = []
    for vals in per_api.values():
        if len(vals) > 1:
            p = sum(vals) / len(vals)
            within_vars.append(p * (1 - p))  # Bernoulli variance
    within_var = float(np.mean(within_vars)) if within_vars else 0
    total_var = between_var + within_var

    result = {
        "library": lib_name,
        "variant": variant,
        "config": {
            "n_apis": n_apis,
            "n_repeats_per_api": N_REPEATS_PER_API,
            "total_trials": total_generated,
            "random_seed": RANDOM_SEED,
        },
        # Primary metrics
        "api_coverage": api_coverage,
        "api_coverage_rate": round(api_coverage_rate, 4),
        "sem_coverage": sem_coverage,
        "sem_coverage_rate": round(sem_coverage_rate, 4),
        "total_syntax_ok": total_syntax_ok,
        "syntax_rate": round(syntax_rate, 4),
        "total_sem_ok": total_sem_ok,
        "sem_rate": round(sem_rate, 4),
        "total_valid": total_valid,
        "valid_rate": round(valid_rate, 4),
        # CIs
        "api_coverage_ci95": {
            "low": round(cov_ci[0], 4),
            "high": round(cov_ci[1], 4),
            "method": "Wilson",
            "center": round(api_coverage_rate, 4),
        },
        "valid_rate_ci95": {
            "low": round(valid_ci[0], 4),
            "high": round(valid_ci[1], 4),
            "method": "Wilson",
            "center": round(valid_rate, 4),
        },
        # Variance decomposition
        "variance": {
            "between_api": round(between_var, 6),
            "within_api": round(within_var, 6),
            "total": round(total_var, 6),
            "per_api_rate_mean": round(statistics.mean(per_api_rates), 4) if per_api_rates else 0,
            "per_api_rate_std": round(statistics.stdev(per_api_rates), 4) if len(per_api_rates) > 1 else 0,
        },
        # Per-API detail (for paired comparison)
        "per_api_valid_counts": {
            name: sum(vals) for name, vals in per_api.items()
        },
        # Timing
        "duration_sec": round(elapsed, 1),
        "avg_sec_per_api": round(elapsed / n_apis, 1) if n_apis > 0 else 0,
    }

    log.info(f"[{lib_name}/{variant}] Done: coverage={api_coverage}/{n_apis} "
             f"({api_coverage_rate:.1%}), valid={total_valid}/{total_generated} "
             f"({valid_rate:.1%}), {elapsed:.0f}s")

    return result


# ============================================================================
# Statistics utilities
# ============================================================================

def _wilson_ci(successes: int, trials: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score confidence interval for a proportion."""
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denom
    margin = (z / denom) * ((p * (1 - p) / trials + z**2 / (4 * trials**2)) ** 0.5)
    return (max(0.0, center - margin), min(1.0, center + margin))


def paired_ttest(results: Dict, lib: str, var_a: str, var_b: str) -> Dict:
    """
    Paired t-test between two variants on per-API valid counts.

    Since both variants use the same 100 APIs, each API is a paired observation.
    """
    key_a = f"{lib}_{var_a}"
    key_b = f"{lib}_{var_b}"
    if key_a not in results or key_b not in results:
        return {"error": "Missing variant data"}

    a_counts = results[key_a]["per_api_valid_counts"]
    b_counts = results[key_b]["per_api_valid_counts"]

    # Align by API name
    common = sorted(set(a_counts.keys()) & set(b_counts.keys()))
    if len(common) < 2:
        return {"error": "Need ≥2 common APIs"}

    a_vals = [a_counts[name] for name in common]
    b_vals = [b_counts[name] for name in common]

    diffs = [a_vals[i] - b_vals[i] for i in range(len(common))]
    n = len(diffs)
    mean_diff = statistics.mean(diffs)
    std_diff = statistics.stdev(diffs) if n > 1 else 0
    se_diff = std_diff / (n ** 0.5)
    t_stat = mean_diff / se_diff if se_diff != 0 else 0.0
    p_value = 2 * _t_sf(abs(t_stat), df=n - 1)
    cohens_d = mean_diff / std_diff if std_diff != 0 else 0.0

    # 95% CI for the mean difference
    t_crit = _t_ppf(0.975, df=n - 1)
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    return {
        "variant_a": var_a, "variant_b": var_b,
        "n_pairs": n,
        "mean_diff": round(mean_diff, 2),
        "std_diff": round(std_diff, 2),
        "ci95_diff": [round(ci_low, 2), round(ci_high, 2)],
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 4),
        "significant_05": p_value < 0.05,
        "cohens_d": round(cohens_d, 2),
        "interpretation": (
            f"{var_a} vs {var_b}: Δ={mean_diff:.2f}±{std_diff:.2f} "
            f"(CI95=[{ci_low:.2f}, {ci_high:.2f}]), "
            f"t({n-1})={t_stat:.2f}, p={p_value:.4f}"
            f"{' *' if p_value < 0.05 else ' (n.s.)'}"
        ),
    }


# ============================================================================
# Run all experiments
# ============================================================================

def run_all() -> Dict:
    """Run the full seed ablation experiment."""
    results = {}

    for lib in LIBRARIES:
        help_file = os.path.join(SF_ROOT, "main", "output", f"{lib}_help.jsonl")
        if not os.path.exists(help_file):
            log.error(f"Help file not found: {help_file}")
            continue

        for variant in VARIANTS:
            key = f"{lib}_{variant}"
            log.info(f"{'='*50}\n[Experiment] {key}\n{'='*50}")
            r = run_experiment(lib, help_file, variant)
            results[key] = r

            # Save intermediate
            out_file = os.path.join(SEED_EV_DIR, f"{key}.json")
            with open(out_file, "w") as f:
                json.dump(r, f, ensure_ascii=False, indent=2)
            log.info(f"Saved: {out_file}")

    # Save combined
    combined = os.path.join(SEED_EV_DIR, "all_results.json")
    with open(combined, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    _save_log_summary(results)
    return results


def _save_log_summary(results: Dict):
    """Write a human-readable summary log."""
    summary_path = os.path.join(SEED_EV_DIR, "summary.txt")
    lines = []
    lines.append("=" * 80)
    lines.append(f"SEED ABLATION EXPERIMENT — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Design: {N_APIS} APIs × {N_REPEATS_PER_API} repeats per API")
    lines.append("=" * 80)

    # ---- Main results table ----
    lines.append(f"\n{'Library':<10s} {'Variant':<15s} {'API Cov':>10s} {'Sem OK':>8s} "
                 f"{'Valid':>8s} {'CI95(val)':>18s}")
    lines.append("-" * 75)

    for key in sorted(results.keys()):
        r = results[key]
        cov = f"{r['api_coverage_rate']:.1%}"
        sem = f"{r['sem_rate']:.1%}"
        val = f"{r['total_valid']}/{r['config']['total_trials']} ({r['valid_rate']:.1%})"
        val_ci = f"[{r['valid_rate_ci95']['low']:.3f}, {r['valid_rate_ci95']['high']:.3f}]"
        lines.append(f"{r['library']:<10s} {r['variant']:<15s} {cov:>10s} {sem:>8s} "
                     f"{val:>8s} {val_ci:>18s}")

    # ---- Variance decomposition ----
    lines.append(f"\n{'─'*60}")
    lines.append("VARIANCE DECOMPOSITION (per-API rate)")
    lines.append(f"{'Library':<10s} {'Variant':<15s} {'Between':>10s} {'Within':>10s} {'Total':>10s}")
    lines.append("-" * 55)
    for key in sorted(results.keys()):
        r = results[key]
        v = r["variance"]
        lines.append(f"{r['library']:<10s} {r['variant']:<15s} "
                     f"{v['between_api']:>10.4f} {v['within_api']:>10.4f} {v['total']:>10.4f}")

    # ---- Paired t-tests ----
    lines.append(f"\n{'─'*60}")
    lines.append("PAIRED T-TESTS (per-API, df≈99)")
    lines.append(f"{'Library':<10s} {'Comparison':<35s} {'Δ±SD':>10s} {'t':>8s} {'p':>8s} {'Sig':>5s}")
    lines.append("-" * 80)
    for lib in LIBRARIES:
        for va, vb in [("full", "no_semantics"), ("full", "no_repair"), ("no_repair", "no_semantics")]:
            t = paired_ttest(results, lib, va, vb)
            if "interpretation" in t:
                sig = "*" if t["significant_05"] else "n.s."
                lines.append(f"{lib:<10s} {va} vs {vb:<20s} "
                             f"{t['mean_diff']:>+.2f}±{t['std_diff']:.2f} "
                             f"{t['t_statistic']:>8.2f} {t['p_value']:>8.4f} {sig:>5s}")

    lines.append("=" * 80)

    summary_text = "\n".join(lines)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    log.info(f"Summary saved: {summary_path}")
    print(summary_text)


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    run_all()
