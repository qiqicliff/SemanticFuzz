"""
Hallucination Analysis Pipeline.

For each API: semantic extraction → recombination → code generation →
execution → LLM hallucination classification on failures.

6 hallucination categories:
  1. 版本漂移 (version drift): API deprecated/renamed/moved between versions
  2. 语义不匹配 (semantic mismatch): combined semantics don't match generated code
  3. 版本错误 (version error): generated code uses wrong API version syntax
  4. 不存在的约束 (non-existent constraint): hallucinated constraint in semantics
  5. 无效的API假设 (invalid API assumption): assumes non-existent parameter/behavior
  6. 提示不合规 (prompt non-compliance): ignores explicit prompt instructions

Output: SF/evaluate/hallucination/result/{lib}_analysis.json
"""

import ast, json, logging, os, random, re, statistics, subprocess, sys, time, traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
os.makedirs(RESULT_DIR, exist_ok=True)

N_APIS = 100
MAX_WORKERS = 6

# ============================================================================
# Logging
# ============================================================================
def _setup_logger():
    logger = logging.getLogger("hallucination")
    logger.setLevel(logging.DEBUG)
    if logger.handlers: return logger
    fh = logging.FileHandler(os.path.join(RESULT_DIR, "experiment.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    logger.addHandler(fh)
    ch = logging.StreamHandler(); ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)-5s] %(message)s"))
    logger.addHandler(ch)
    return logger
log = _setup_logger()

# ============================================================================
# Import pipeline components from evaluate
# ============================================================================
sys.path.insert(0, SF_ROOT)
from evaluate.semantic_eval import (
    extract_semantics, recombine_semantics, generate_test_code,
    check_syntax, check_valid, check_semantic_valid, _extract_code, deduplicate_codes,
)

# ============================================================================
# Execution with error capture
# ============================================================================
def execute_code(code: str, timeout: int = 10) -> Dict:
    """Execute code and capture full output: stdout, stderr, traceback, returncode."""
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        return {"returncode": r.returncode, "stdout": r.stdout[:2000], "stderr": r.stderr[:2000],
                "error_type": None, "error_line": None}
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "", "stderr": "TIMEOUT",
                "error_type": "TimeoutExpired", "error_line": None}
    except Exception as e:
        return {"returncode": -1, "stdout": "", "stderr": str(e),
                "error_type": type(e).__name__, "error_line": None}


# ============================================================================
# LLM Hallucination Classifier
# ============================================================================
def classify_hallucination(api_name: str, code: str, semantics: Dict,
                           exec_result: Dict, check_all: bool = True) -> Dict:
    """
    Classify hallucinations in generated code.

    For FAILED code: classify the error type.
    For ALL code (check_all=True): detect semantic mismatches even if code runs.
    """
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    # For successful code, only check for semantic mismatch (lighter check)
    if exec_result["returncode"] == 0 and check_all:
        sem_summary = json.dumps({
            "definition": semantics.get("definition", "")[:150],
            "params": {k: v.get("values", []) for k, v in semantics.get("param", {}).items()},
        }, ensure_ascii=False)
        prompt = f"""检查代码是否与语义要求一致。只关注关键不一致。

API: {api_name}
语义: {sem_summary}
代码: ```python\n{code[:500]}\n```

判断：
- no_issue: 代码与语义一致
- 语义不匹配: 代码与语义要求明显不一致（如参数类型错、功能理解错、调用方式错）

输出JSON: {{"type":"no_issue 或 语义不匹配","reason":"简短理由"}}"""

        llm = get_llm_client()
        raw = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role":"user","content":prompt}],
                       timeout=20, max_tokens=100, step="halluc_check", api_name=api_name)
        if not raw: return {"hallucination_type": "no_issue", "reason": "checker_failed"}
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"): cleaned = cleaned.split("\n",1)[-1][:-3]
            result = json.loads(cleaned)
            t = result.get("type", "no_issue")
            if t == "no_issue":
                return {"hallucination_type": "no_issue", "reason": ""}
            else:
                return {"hallucination_type": "语义不匹配(运行成功)", "reason": result.get("reason","")}
        except:
            return {"hallucination_type": "no_issue", "reason": ""}

    # For failed code: full classification
    if exec_result["returncode"] != 0:
        stderr = exec_result.get("stderr", "")[:500]
        sem_summary = json.dumps({
            "definition": semantics.get("definition", "")[:200],
            "constraint": semantics.get("syntax_constraint", "")[:200],
            "params": {k: v.get("values", []) for k, v in semantics.get("param", {}).items()},
        }, ensure_ascii=False)

        prompt = f"""分析以下API测试代码失败的原因。判断失败属于哪种幻觉类型。

API: {api_name}
语义: {sem_summary}
代码: ```python\n{code[:800]}\n```
错误: {stderr}

类型(选一)：1.语义不匹配 2.约束不存在 3.版本漂移 4.无效的API假设 5.提示不合规 6.其他(非幻觉)
输出JSON: {{"type":"1-6","type_name":"类型","reason":"理由","confidence":"high/medium/low"}}"""

        llm = get_llm_client()
        raw = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role":"user","content":prompt}],
                       timeout=30, max_tokens=200, step="halluc_classify", api_name=api_name)
        if not raw: return {"hallucination_type": "unknown", "confidence": "low", "reason": "classifier_failed"}
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"): cleaned = cleaned.split("\n", 1)[-1][:-3]
            result = json.loads(cleaned)
            return {"hallucination_type": result.get("type_name", "unknown"),
                    "type_number": result.get("type","?"), "confidence": result.get("confidence","low"),
                    "reason": result.get("reason","")}
        except:
            return {"hallucination_type": "parse_error", "confidence": "low", "reason": raw[:100]}

    return {"hallucination_type": "no_issue", "reason": ""}


# ============================================================================
# Main pipeline
# ============================================================================
def run_library(lib: str, help_file: str) -> Dict:
    """Run hallucination analysis for one library."""
    with open(help_file) as f:
        all_apis = [json.loads(l) for l in f if l.strip()]
    rng = random.Random(42)
    apis = rng.sample(all_apis, min(N_APIS, len(all_apis)))
    log.info(f"[{lib}] {len(apis)} APIs")

    # Phase 1: Extract semantics + build combos
    api_combos = {}
    t0 = time.time()
    for i, api_doc in enumerate(apis):
        api_name = api_doc["api_name"]
        semantics = extract_semantics(api_name, api_doc["help_msg"])
        if not semantics:
            api_combos[api_name] = []
            continue
        for k in ["definition", "syntax_constraint", "param", "functionality", "example"]:
            semantics.setdefault(k, "" if k in ("definition", "syntax_constraint") else ({} if k == "param" else []))
        api_combos[api_name] = recombine_semantics(semantics)
        if (i + 1) % 25 == 0:
            log.info(f"  [{lib}] Extracted {i+1}/{len(apis)} ({time.time()-t0:.0f}s)")

    total_combos = sum(len(c) for c in api_combos.values())
    log.info(f"[{lib}] {len(apis)} APIs, {total_combos} combos ({time.time()-t0:.0f}s)")

    # Phase 2: Generate + Execute + Classify for each combo
    all_results = []
    for api_name, combos in api_combos.items():
        if not combos: continue
        # Get full semantics for this API
        api_sem = None
        for d in apis:
            if d["api_name"] == api_name:
                s = extract_semantics(api_name, d["help_msg"])
                if s: api_sem = s
                break

        # Generate code for each combo
        gen_items = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(generate_test_code, api_name, c): i for i, c in enumerate(combos)}
            for future in as_completed(futures):
                i = futures[future]
                gen_items.append({"combo_idx": i, "code": future.result(), "combo": combos[i]})

        # Execute + classify
        for item in gen_items:
            code = item["code"]
            if not code:
                all_results.append({"api_name": api_name, "code": None, "exec": {"returncode": -1},
                                    "hallu": {"hallucination_type": "generation_failed"}})
                continue

            exec_result = execute_code(code)
            hallu = classify_hallucination(api_name, code, api_sem or {}, exec_result)
            all_results.append({
                "api_name": api_name, "code": code, "combo": item["combo"],
                "exec": exec_result, "hallu": hallu,
            })

    # Phase 3: Aggregate
    total = len(all_results)
    success = sum(1 for r in all_results if r["exec"]["returncode"] == 0)
    failures = total - success

    type_counts = defaultdict(int)
    success_with_hallu = 0
    for r in all_results:
        t = r["hallu"].get("hallucination_type", "unknown")
        if r["exec"]["returncode"] != 0:
            type_counts[t] += 1
        elif t != "no_issue":
            type_counts[t] += 1
            success_with_hallu += 1

    result = {
        "library": lib, "n_apis": len(apis), "total_combos": total_combos,
        "total_programs": total, "success": success, "failures": failures,
        "success_rate": success / total if total else 0,
        "success_with_hallucination": success_with_hallu,
        "hallucination_counts": dict(type_counts),
        "per_program": all_results,
    }

    with open(os.path.join(RESULT_DIR, f"{lib}_analysis.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def print_report(results: Dict):
    print("\n" + "=" * 80)
    print("HALLUCINATION ANALYSIS")
    print("=" * 80)
    for lib, r in results.items():
        print(f"\n{lib}: {r['success']}/{r['total_programs']} success ({r['success_rate']:.1%})")
        counts = r["hallucination_counts"]
        for t in sorted(counts, key=counts.get, reverse=True):
            print(f"  {t}: {counts[t]} ({counts[t]/r['failures']*100:.1f}%)" if r['failures'] else f"  {t}: {counts[t]}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("libs", nargs="*", default=["pt", "tf"], help="Libraries to analyze")
    args = p.parse_args()

    all_results = {}
    for lib in args.libs:
        help_file = os.path.join(SF_ROOT, "main", "output", f"{lib}_help.jsonl")
        if os.path.exists(help_file):
            log.info(f"\n{'='*60}\nRunning {lib}\n{'='*60}")
            all_results[lib] = run_library(lib, help_file)
        else:
            log.error(f"Help file not found: {help_file}")
    print_report(all_results)
