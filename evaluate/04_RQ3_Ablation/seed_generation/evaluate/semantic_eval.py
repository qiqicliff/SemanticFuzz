"""
Experiment 2: Semantic Ablation Study.

Tests how removing each semantic category affects test program quality.

5 variants (definition is NEVER ablated):
  1. Full:            all 5 categories
  2. No-constraint:   remove syntax_constraint
  3. No-param:        remove param
  4. No-func:         remove functionality
  5. No-example:      remove example

Pipeline per API:
  1. Extract:   LLM extracts 5-category semantics from raw help_msg
  2. Ablate:    remove one category
  3. Recombine: partition + pairwise combination → test configurations
  4. Generate:  CoT prompt → test program per configuration
  5. Validate:  syntax + deterministic semantic check (API call, import, params)

All intermediate results saved as JSONL in SF/evaluate/semantic_ev/.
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
from typing import Dict, List, Optional

from .config import SEMANTIC_EV_DIR, SF_ROOT

# ============================================================================
# Config
# ============================================================================
N_APIS = 100
VARIANTS = ["full", "no_constraint", "no_param", "no_func", "no_example"]
ABLATE_MAP = {
    "full": None,
    "no_constraint": "syntax_constraint",
    "no_param": "param",
    "no_func": "functionality",
    "no_example": "example",
}
MAX_WORKERS = 6
RANDOM_SEED = 42

# ============================================================================
# Logging
# ============================================================================
def _setup_logger():
    logger = logging.getLogger("semantic_eval")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    os.makedirs(SEMANTIC_EV_DIR, exist_ok=True)
    fh = logging.FileHandler(os.path.join(SEMANTIC_EV_DIR, "experiment.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    logger.addHandler(fh)
    ch = logging.StreamHandler(); ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)-5s] %(message)s"))
    logger.addHandler(ch)
    return logger

log = _setup_logger()

# ============================================================================
# Validation (reused from seed_eval)
# ============================================================================
def check_syntax(code: str) -> bool:
    try: ast.parse(code); return True
    except SyntaxError: return False

def check_valid(code: str, timeout: int = 10) -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except: return False


def _ast_similarity(code1: str, code2: str) -> float:
    """Compute AST structural similarity (0.0 to 1.0)."""
    import ast as ast_m, re as _re
    def _dump(c):
        try:
            cleaned = c.strip()
            lines = [l[4:] if l.strip().startswith('>>> ') else l for l in cleaned.split('\n')]
            cleaned = '\n'.join(l for l in lines if l.strip() and any(
                kw in l for kw in ['(', '=', 'import', 'def', 'class', 'from', '.', 'print', 'flow', 'paddle']))
            tree = ast_m.parse(cleaned)
            return ast_m.dump(tree, annotate_fields=False)
        except: return None
    d1, d2 = _dump(code1), _dump(code2)
    if d1 is None or d2 is None: return 0.0
    if d1 == d2: return 1.0
    def _counts(s):
        c = {}
        for m in _re.finditer(r'([A-Z][a-zA-Z]*)[(\[]', s): c[m.group(1)] = c.get(m.group(1),0)+1
        return c
    c1, c2 = _counts(d1), _counts(d2)
    all_t = set(c1.keys()) | set(c2.keys())
    if not all_t: return 0.0
    inter = sum(min(c1.get(t,0), c2.get(t,0)) for t in all_t)
    union = sum(max(c1.get(t,0), c2.get(t,0)) for t in all_t)
    return inter / union if union > 0 else 0.0


def deduplicate_codes(codes: List[Dict], threshold: float = 0.95) -> List[Dict]:
    """
    Remove duplicate/semantically-identical codes. Two codes are duplicates if:
      - Identical text, OR
      - AST node-type similarity > threshold

    Keeps the first occurrence and marks duplicates.
    Returns deduplicated list with '_dup_of' field on removed items.
    """
    if len(codes) <= 1:
        return codes

    kept = []
    for i, item in enumerate(codes):
        code = (item.get("code") or "").strip()
        if not code:
            item["_dup_of"] = None
            kept.append(item)
            continue

        is_dup = False
        for prev in kept:
            prev_code = (prev.get("code") or "").strip()
            if not prev_code or prev.get("_dup_of") is not None:
                continue
            # Exact match
            if code == prev_code:
                item["_dup_of"] = prev.get("combo_idx", "?")
                is_dup = True
                break
            # AST similarity
            sim = _ast_similarity(code, prev_code)
            if sim >= threshold:
                item["_dup_of"] = prev.get("combo_idx", "?")
                item["_dup_sim"] = round(sim, 4)
                is_dup = True
                break

        if not is_dup:
            item["_dup_of"] = None
        kept.append(item)

    return kept

def check_semantic_valid(code: str, api_name: str) -> tuple:
    """Fast deterministic check: API call present + correct import."""
    code_clean = code.strip()
    func_name = api_name.split(".")[-1]
    full_api = api_name
    has_api = full_api in code_clean or func_name in code_clean
    if not has_api:
        return False, f"API调用缺失: {func_name}"
    lib = api_name.split(".")[0]
    expected = {"oneflow": ["import oneflow as flow", "from oneflow"],
                "paddle": ["import paddle", "from paddle"],
                "torch": ["import torch", "from torch"],
                "tensorflow": ["import tensorflow as tf", "from tensorflow"]}
    imports = expected.get(lib, [f"import {lib}"])
    has_import = any(imp in code_clean for imp in imports)
    if not has_import:
        return False, f"导入缺失"
    return True, ""

def _extract_code(raw: str) -> str:
    import re
    if not raw: return ""
    matches = re.findall(r'```(?:python)?\s*\n(.*?)```', raw, re.DOTALL)
    return matches[-1].strip() if matches else raw.replace("```python","").replace("```","").strip()

# ============================================================================
# Semantic extraction prompt (self-contained, no dependency on main.semantic_extractor)
# ============================================================================

EXTRACT_SYSTEM = """你是一个精确的文档结构提取器。将API文档内容填入固定的JSON模板。只填文档明确写的内容。"""

EXTRACT_PROMPT = """请将以下API文档的内容填入固定的JSON模板。严格使用文档原文。

## API文档
{help_msg}

---

### 1. definition（字符串）
- 填写API的核心功能说明，文档原文直接填入，保留换行

### 2. syntax_constraint（字符串）
填入文档中的**硬性约束**（违反后必然出错）。只提取：互斥规则、异常条件("Throws RuntimeError")、使用限制("Only CPU")、必须满足的前提("must be 2D")、Note/Warning约束性内容。
**不要提取**：参数取值范围、参数默认行为、一般功能描述。
**宁可漏提不可误提**。无则空字符串。

### 3. param（对象）
每个参数：values填文档标注的**类型名**(如oneflow.dtype、bool、array_like)作为单元素数组。**绝不枚举子类型**。无标注填["未标注类型"]。
格式：{{"参数名":{{"description":"原文","values":["类型"],"source":"原文"}}}}

### 4. functionality（数组）
提取文档中API行为描述：功能描述("Returns X")、等价关系("equivalent to Y")、条件分支("If A then B")、约束异常("Throws")、行为保证("shares memory")。
格式：{{"scenario":"简短概括","variations":["原文"],"rationale":"文档明确描述的行为"}}

### 5. example（数组）
提取文档中每个代码示例。code为代码原文(含>>>提示符)，source为"文档原文"。无则空数组[]。

输出JSON（不要markdown包裹）：{{"definition":"...","syntax_constraint":"...","param":{{...}},"functionality":[...],"example":[...]}}"""


def extract_semantics(api_name: str, help_msg: str) -> Optional[Dict]:
    """LLM extracts 5-category semantics from raw help_msg. Uses 80B model."""
    from main.llm_client import get_llm_client
    from main.config import STEP2_ACTIVE_PARAM_ENDPOINT

    prompt = EXTRACT_PROMPT.format(help_msg=help_msg)
    llm = get_llm_client()
    raw = llm.chat(STEP2_ACTIVE_PARAM_ENDPOINT,
                   [{"role":"system","content":EXTRACT_SYSTEM},
                    {"role":"user","content":prompt}],
                   timeout=90, max_tokens=4096, step="sem_extract", api_name=api_name)
    if not raw: return None
    cleaned = raw.strip()
    if cleaned.startswith("```"): cleaned = cleaned.split("\n",1)[-1]
    if cleaned.endswith("```"): cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    import re as _re2
    cleaned = _re2.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', cleaned)
    try: return json.loads(cleaned)
    except:
        m = _re2.search(r'\{.*\}', cleaned, _re2.DOTALL)
        if m:
            try: return json.loads(_re2.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', m.group()))
            except: return None
        return None


def ablate_semantics(semantics: Dict, remove_category: Optional[str]) -> Dict:
    """Remove one category, keep others."""
    ablated = dict(semantics)
    if remove_category and remove_category in ablated:
        val = ablated[remove_category]
        if isinstance(val, dict): ablated[remove_category] = {}
        elif isinstance(val, list): ablated[remove_category] = []
        else: ablated[remove_category] = ""
    return ablated


def recombine_semantics(semantics: Dict) -> List[Dict]:
    """
    Build test configurations from semantics.
    Pairs func scenarios with param values (not cartesian product).
    Caps at 5 combos per API.
    """
    params = semantics.get("param", {})
    functionality = semantics.get("functionality", [])
    examples = semantics.get("example", [])
    definition = semantics.get("definition", "")
    syntax_constraint = semantics.get("syntax_constraint", "")
    example_code = examples[0]["code"] if examples else ""

    MAX_COMBOS = 5
    MIN_COMBOS = 3  # ensure fair comparison across variants

    # Build param variations
    param_names = list(params.keys())
    param_values_list = [params[n].get("values", [params[n].get("type", "default")])
                         for n in param_names] if param_names else []

    if param_names and len(param_names) == 1:
        param_combos = [{param_names[0]: v} for v in param_values_list[0]]
    elif param_names:
        from itertools import product
        total = 1
        for vs in param_values_list: total *= len(vs)
        if total <= 20:
            param_combos = [dict(zip(param_names, combo)) for combo in product(*param_values_list)]
        else:
            from allpairspy import AllPairs
            param_combos = [dict(zip(param_names, pairs)) for pairs in AllPairs(param_values_list)]
    else:
        param_combos = [{}]

    # Ensure minimum param combos by cycling if too few
    while len(param_combos) < MIN_COMBOS and param_combos:
        param_combos.append(param_combos[len(param_combos) % len(param_combos)])

    # Pair func scenarios with param combos (not multiply)
    combinations = []
    if functionality:
        for i, f_item in enumerate(functionality):
            if len(combinations) >= MAX_COMBOS:
                break
            pc = param_combos[i % len(param_combos)] if param_combos else {}
            combinations.append({
                "param_choices": pc,
                "active_scenario": f_item["scenario"],
                "active_variations": f_item["variations"],
                "context": {"definition": definition, "syntax_constraint": syntax_constraint},
                "example_ref": example_code,
            })
    elif param_combos:
        for pc in param_combos:
            if len(combinations) >= MAX_COMBOS:
                break
            combinations.append({
                "param_choices": pc,
                "context": {"definition": definition, "syntax_constraint": syntax_constraint},
                "example_ref": example_code,
            })

    if not combinations:
        combinations = [{"param_choices": {}, "context": semantics, "example_ref": example_code}]

    return combinations


def generate_test_code(api_name: str, combo: Dict) -> Optional[str]:
    """Generate one test program. Uses coder model."""
    from main.llm_client import get_llm_client
    from main.config import STEP3_CODE_GEN_ENDPOINT

    # Build prompt directly from combo
    ctx = combo.get("context", {})
    definition = ctx.get("definition", "")
    constraint = ctx.get("syntax_constraint", "")
    param_choices = combo.get("param_choices", {})
    scenario = combo.get("active_scenario", "")
    example_ref = combo.get("example_ref", "")

    lib = api_name.split(".")[0]
    import_stmt = {"oneflow": "import oneflow as flow", "paddle": "import paddle",
                   "torch": "import torch", "tensorflow": "import tensorflow as tf"}.get(lib, f"import {lib}")

    # Build prompt: definition is the truth, everything else is guidance
    parts = [f"为 {api_name} 生成可运行的API调用代码。\n"]

    if definition:
        parts.append(f"## API功能\n{definition}\n")

    if scenario:
        parts.append(f"## 场景\n{scenario}\n")

    if param_choices:
        parts.append(f"## 参数\n{json.dumps(param_choices, ensure_ascii=False)}\n")

    if constraint:
        parts.append(f"## 语法规则（仅用于确保正确性，不限制功能）\n{constraint}\n")

    if example_ref:
        parts.append(f"## 代码参考\n```python\n{example_ref}\n```\n")

    parts.append(f"## 输出\n1. {import_stmt}\n2. 只输出可执行Python代码，不要解释\n3. 直接调用{api_name}，确保语法正确")

    prompt = "\n".join(parts)
    llm = get_llm_client()
    code = llm.chat(STEP3_CODE_GEN_ENDPOINT, [{"role":"user","content":prompt}],
                    timeout=60, step="sem_gen", api_name=api_name)
    return _extract_code(code) if code else None


# ============================================================================
# Main experiment per (library, variant)
# ============================================================================
def run_ablation(lib_name: str, help_file: str, variant: str) -> Dict:
    """Run semantic ablation for one variant, 10 APIs."""
    remove_cat = ABLATE_MAP[variant]

    # Load APIs
    with open(help_file) as f:
        all_apis = [json.loads(l) for l in f if l.strip()]
    rng = random.Random(RANDOM_SEED)
    apis = rng.sample(all_apis, min(N_APIS, len(all_apis)))

    log.info(f"[{lib_name}/{variant}] {len(apis)} APIs, ablate: {remove_cat}")

    # Output JSONL files
    extract_file = os.path.join(SEMANTIC_EV_DIR, f"{lib_name}_{variant}_extract.jsonl")
    decompose_file = os.path.join(SEMANTIC_EV_DIR, f"{lib_name}_{variant}_decompose.jsonl")
    recombine_file = os.path.join(SEMANTIC_EV_DIR, f"{lib_name}_{variant}_recombine.jsonl")
    generate_file = os.path.join(SEMANTIC_EV_DIR, f"{lib_name}_{variant}_generate.jsonl")

    total_programs = 0
    total_syn_ok = 0
    total_sem_ok = 0
    total_val_ok = 0
    all_fitnesses = []
    per_api_results = []

    t_start = time.time()

    for api_doc in apis:
        api_name = api_doc["api_name"]
        help_msg = api_doc["help_msg"]

        # ---- Step 1: Extract FULL 5-category semantics ----
        semantics = extract_semantics(api_name, help_msg)
        if not semantics:
            per_api_results.append({"api_name": api_name, "valid": 0, "total": 0})
            continue
        semantics.setdefault("definition", "")
        semantics.setdefault("syntax_constraint", "")
        semantics.setdefault("param", {})
        semantics.setdefault("functionality", [])
        semantics.setdefault("example", [])

        with open(extract_file, "a") as f:
            f.write(json.dumps({"api_name": api_name, "semantics": semantics}, ensure_ascii=False) + "\n")

        # ---- Step 2: Build combos from FULL semantics (FIXED set) ----
        full_combos = recombine_semantics(semantics)

        with open(recombine_file, "a") as f:
            f.write(json.dumps({"api_name": api_name, "n_combos": len(full_combos)}, ensure_ascii=False) + "\n")

        # ---- Step 3: Ablate target category from EACH combo ----
        for combo in full_combos:
            if remove_cat == "syntax_constraint":
                combo.get("context", {})["syntax_constraint"] = ""
            elif remove_cat == "param":
                combo["param_choices"] = {}
            elif remove_cat == "functionality":
                combo["active_scenario"] = ""
                combo["active_variations"] = []
            elif remove_cat == "example":
                combo["example_ref"] = ""

        with open(decompose_file, "a") as f:
            f.write(json.dumps({"api_name": api_name, "ablated": remove_cat, "sample": full_combos[0] if full_combos else {}}, ensure_ascii=False) + "\n")

        # ---- Step 4: Generate code for each combo (parallel) ----
        from concurrent.futures import ThreadPoolExecutor, as_completed
        gen_items = [None] * len(full_combos)
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(generate_test_code, api_name, combo): idx
                       for idx, combo in enumerate(full_combos)}
            for future in as_completed(futures):
                idx = futures[future]
                gen_items[idx] = {"combo_idx": idx, "code": future.result()}

        # ---- Step 5: Deduplicate ----
        n_before = len(gen_items)
        gen_items = deduplicate_codes(gen_items)
        n_dups = sum(1 for g in gen_items if g.get("_dup_of") is not None)

        # ---- Step 6: Validate and count ----
        api_valid = 0
        for item in gen_items:
            idx = item["combo_idx"]
            code = item["code"]
            is_dup = item.get("_dup_of") is not None
            total_programs += 1

            if not code:
                with open(generate_file, "a") as f:
                    f.write(json.dumps({"api_name": api_name, "combo_idx": idx,
                                        "code": None, "syn_ok": False, "sem_ok": False,
                                        "val_ok": False, "is_dup": is_dup}, ensure_ascii=False) + "\n")
                continue

            syn = check_syntax(code)
            total_syn_ok += syn

            if is_dup:
                sem_ok = False
                val = False
            else:
                sem_ok, _ = check_semantic_valid(code, api_name) if syn else (False, "syntax_error")
                if sem_ok: total_sem_ok += 1
                val = check_valid(code) if sem_ok else False

            if val: total_val_ok += 1; api_valid += 1
            from .fitness import compute_fitness
            fit = compute_fitness(code) if val and not is_dup else {"fitness": 0, "error": "invalid"}
            if fit.get("error") is None: all_fitnesses.append(fit["fitness"])

            with open(generate_file, "a") as f:
                f.write(json.dumps({"api_name": api_name, "combo_idx": idx, "code": code,
                                    "syn_ok": syn, "sem_ok": sem_ok, "val_ok": val,
                                    "is_dup": is_dup, "fitness": fit.get("fitness", 0)}, ensure_ascii=False) + "\n")

        per_api_results.append({"api_name": api_name, "valid": api_valid, "total": len(full_combos)})

    elapsed = time.time() - t_start

    # Compute metrics — count valid programs, not percentage
    sem_cov = sum(1 for r in per_api_results if r.get("valid", 0) > 0)
    avg_fitness = statistics.mean(all_fitnesses) if all_fitnesses else 0
    std_fitness = statistics.stdev(all_fitnesses) if len(all_fitnesses) > 1 else 0

    result = {
        "library": lib_name, "variant": variant, "ablated": remove_cat,
        "n_apis": len(apis), "total_programs": total_programs,
        "sem_coverage": sem_cov,
        "total_val_ok": total_val_ok,
        "avg_fitness": round(avg_fitness, 2), "std_fitness": round(std_fitness, 2),
        "duration_sec": round(elapsed, 1),
        "per_api": per_api_results,
    }

    log.info(f"[{lib_name}/{variant}] Done: sem_cov={sem_cov}/{len(apis)}, "
             f"valid={total_val_ok}, "
             f"fitness={avg_fitness:.1f}±{std_fitness:.1f}, {elapsed:.0f}s")

    return result


# ============================================================================
# Run all
# ============================================================================
def run_all(lib: str = "oneflow") -> Dict:
    """Run all 5 variants. Extract + combine ONCE, share combos across variants."""
    help_file = os.path.join(SF_ROOT, "main", "output", f"{lib}_help.jsonl")
    if not os.path.exists(help_file):
        log.error(f"Help not found: {help_file}")
        return {}

    # Load APIs once
    with open(help_file) as f:
        all_apis = [json.loads(l) for l in f if l.strip()]
    rng = random.Random(RANDOM_SEED)
    apis = rng.sample(all_apis, min(N_APIS, len(all_apis)))
    log.info(f"Loaded {len(apis)} APIs")

    # ---- Phase 1: Extract + Recombine ONCE per API ----
    api_combos = {}
    t0 = time.time()
    for i, api_doc in enumerate(apis):
        api_name = api_doc["api_name"]
        semantics = extract_semantics(api_name, api_doc["help_msg"])
        if not semantics:
            api_combos[api_name] = []
            continue
        semantics.setdefault("definition", "")
        semantics.setdefault("syntax_constraint", "")
        semantics.setdefault("param", {})
        semantics.setdefault("functionality", [])
        semantics.setdefault("example", [])
        api_combos[api_name] = recombine_semantics(semantics)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            log.info(f"  Extracted {i+1}/{len(apis)} APIs ({elapsed:.0f}s)")
    log.info(f"Extracted {len(api_combos)} APIs, {sum(len(c) for c in api_combos.values())} combos ({time.time()-t0:.0f}s)")

    # Count total combos (same for all variants)
    total_combos = sum(len(c) for c in api_combos.values())

    # ---- Phase 2: For each variant, ablate + generate + validate ----
    results = {}
    for variant in VARIANTS:
        remove_cat = ABLATE_MAP[variant]
        log.info(f"[{lib}/{variant}] {len(apis)} APIs, {total_combos} combos, ablate: {remove_cat}")

        generate_file = os.path.join(SEMANTIC_EV_DIR, f"{lib}_{variant}_generate.jsonl")
        total_val_ok = 0
        sem_cov = 0
        all_fitnesses = []

        for api_name, full_combos in api_combos.items():
            if not full_combos:
                continue

            # Clone and ablate each combo
            combos = []
            for c in full_combos:
                cc = json.loads(json.dumps(c))  # deep copy
                if remove_cat == "syntax_constraint":
                    cc.get("context", {})["syntax_constraint"] = ""
                elif remove_cat == "param":
                    cc["param_choices"] = {}
                elif remove_cat == "functionality":
                    cc["active_scenario"] = ""
                    cc["active_variations"] = []
                elif remove_cat == "example":
                    cc["example_ref"] = ""
                combos.append(cc)

            # Generate (parallel)
            from concurrent.futures import ThreadPoolExecutor, as_completed
            gen_items = [None] * len(combos)
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = {executor.submit(generate_test_code, api_name, c): i
                           for i, c in enumerate(combos)}
                for future in as_completed(futures):
                    i = futures[future]
                    gen_items[i] = {"combo_idx": i, "code": future.result()}

            # Dedup
            gen_items = deduplicate_codes(gen_items)

            # Validate in parallel (subprocess calls are I/O bound)
            def validate_one(item):
                code = item["code"]
                is_dup = item.get("_dup_of") is not None
                if not code:
                    return {**item, "syn_ok": False, "sem_ok": False, "val_ok": False, "fitness": 0}
                syn = check_syntax(code)
                if is_dup:
                    val = False; sem_ok = False
                else:
                    sem_ok, _ = check_semantic_valid(code, api_name) if syn else (False, "")
                    val = check_valid(code) if sem_ok else False
                from .fitness import compute_fitness
                fit = compute_fitness(code) if val and not is_dup else {"fitness": 0, "error": "invalid"}
                return {**item, "syn_ok": syn, "sem_ok": sem_ok, "val_ok": val,
                        "fitness": fit.get("fitness", 0) if fit.get("error") is None else 0,
                        "fit_ok": fit.get("error") is None}

            with ThreadPoolExecutor(max_workers=6) as vpool:
                vfutures = [vpool.submit(validate_one, item) for item in gen_items]
                validated = [f.result() for f in vfutures]

            api_valid = 0
            for item in validated:
                if item["val_ok"]: total_val_ok += 1; api_valid += 1
                if item.get("fit_ok"): all_fitnesses.append(item["fitness"])
                with open(generate_file, "a") as f:
                    f.write(json.dumps({"api_name": api_name, "combo_idx": item["combo_idx"],
                                        "code": item["code"], "val_ok": item["val_ok"],
                                        "is_dup": item.get("_dup_of") is not None,
                                        "fitness": item["fitness"]}, ensure_ascii=False) + "\n")
            if api_valid > 0:
                sem_cov += 1

        avg_fit = statistics.mean(all_fitnesses) if all_fitnesses else 0
        std_fit = statistics.stdev(all_fitnesses) if len(all_fitnesses) > 1 else 0
        r = {"library": lib, "variant": variant, "ablated": remove_cat,
             "n_apis": len(apis), "total_programs": total_combos,
             "sem_coverage": sem_cov, "total_val_ok": total_val_ok,
             "avg_fitness": round(avg_fit, 2), "std_fitness": round(std_fit, 2)}
        results[f"{lib}_{variant}"] = r
        with open(os.path.join(SEMANTIC_EV_DIR, f"{lib}_{variant}_result.json"), "w") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        log.info(f"[{lib}/{variant}] Done: cov={sem_cov}/{len(apis)}, valid={total_val_ok}/{total_combos}")

    with open(os.path.join(SEMANTIC_EV_DIR, "all_results.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    _print_report(results)
    _save_summary(results)
    return results


def _print_report(results: Dict):
    print("\n" + "=" * 75)
    print("SEMANTIC ABLATION — Valid Programs (same combos per API)")
    print("=" * 75)
    print(f"{'Variant':<16s} {'API Cov':>8s} {'Valid':>8s} {'Fitness':>12s}")
    print("-" * 50)
    for key in sorted(results.keys()):
        r = results[key]
        print(f"{r['variant']:<16s} {r['sem_coverage']}/{r['n_apis']:>3d}  "
              f"{r['total_val_ok']:>5d}    {r['avg_fitness']:>8.2f}±{r['std_fitness']:.2f}")
    print("=" * 75)


def _save_summary(results: Dict):
    path = os.path.join(SEMANTIC_EV_DIR, "summary.txt")
    lines = ["=" * 60, f"SEMANTIC ABLATION — {datetime.now():%Y-%m-%d %H:%M}", "=" * 60]
    lines.append(f"\n{'Variant':<16s} {'API Cov':>8s} {'Valid':>8s} {'Fitness':>12s}")
    lines.append("-" * 50)
    for key in sorted(results.keys()):
        r = results[key]
        lines.append(f"{r['variant']:<16s} {r['sem_coverage']}/{r['n_apis']:>4d}  "
                     f"{r['total_val_ok']:>5d}    {r['avg_fitness']:>8.2f}±{r['std_fitness']:.2f}")
    lines.append("=" * 60)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Summary: {path}")


if __name__ == "__main__":
    run_all("oneflow")
