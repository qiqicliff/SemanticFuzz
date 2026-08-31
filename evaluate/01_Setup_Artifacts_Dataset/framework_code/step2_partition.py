"""
Step 2: Semantic analysis and parameter-space partitioning.

Reads API help messages (from Step 1), uses LLMs to:
  1. Classify and constrain API parameters
  2. Extract functional interaction semantics
  3. Generate initial test code
  4. Apply pairwise combination algorithm

Writes results to partition_{lib}.jsonl with buffered, atomic writes.
"""

import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from datetime import datetime
from typing import Any, Dict, Iterator, Optional, Set

from allpairspy import AllPairs

from .config import (
    ensure_directories, get_lib_name, WORK_DIR,
    STEP2_BUFFER_SIZE, STEP2_FLUSH_INTERVAL, STEP2_MAX_WORKERS,
    STEP2_TASK_TIMEOUT,
    STEP2_ACTIVE_PARAM_ENDPOINT, STEP2_FUNC_PART_ENDPOINT,
    STEP2_INIT_CODE_ENDPOINT, STEP2_REPAIR_ENDPOINT,
)
from .llm_client import get_llm_client
from .logger import app_logger, stats_logger


# ============================================================================
# Unified semantic extraction
# ============================================================================

EXTRACT_SYSTEM = """你是一个精确的文档结构提取器。将API文档内容填入固定的JSON模板。只填文档明确写的内容。"""

EXTRACT_PROMPT = """请将以下API文档的内容填入固定的JSON模板。严格使用文档原文。

## API文档
{api_doc}

---

### 1. definition（字符串）
- 填写API的核心功能说明
- 文档原文直接填入，保留换行
- 如果没有明确说明，填 "文档未明确说明"

### 2. syntax_constraint（字符串）

填入文档中的**硬性约束**（违反后必然出错）。

**以下属于硬性约束（要提取）：**
- 互斥规则："X and Y are mutually exclusive"
- 异常条件："Throws RuntimeError if X"
- 使用限制："Works only for CPU tensors"、"Only available in dygraph mode"
- 必须满足的前提："input must be a 2D tensor"
- Note/Warning 中的约束性内容

**以下不属于硬性约束（不要提取）：**
- 参数取值范围："dim within [-N-1, N+1)" → 属于 param
- 参数默认行为："If keepdim is True, then..." → 属于 functionality
- 一般功能描述："Returns a tensor..." → 属于 definition

**宁可漏提，不可误提。不确定就不填。**
如果文档没有硬性约束，填空字符串 ""

### 3. param（对象）
- 遍历文档列出的每个参数
- **关键**：values 字段只填文档中标注的**参数类型名**（如 oneflow.dtype、bool、array_like），作为一个单元素数组
- **绝对不要**枚举类型的具体取值（如不要从 oneflow.dtype 拆出 float32/int64）
- 如果文档没有标注类型，填 ["未标注类型"]

格式：{{ "参数名": {{ "description": "参数说明原文", "values": ["文档标注的类型"], "source": "文档原文" }} }}

示例：
- 文档写 dtype (oneflow.dtype, optional): ... → values: ["oneflow.dtype"]
- 文档写 requires_grad (bool, optional): ... → values: ["bool"]
- 文档写 data (array_like): ... → values: ["array_like"]
- 参数没有类型标注 → values: ["未标注类型"]

### 4. functionality（数组）
- 将文档中对API行为的描述逐条提取
- scenario: 行为的简短中文概括
- variations: 文档原文中描述该行为的具体语句（单元素数组）
- rationale: "文档明确描述的行为"

以下5类都要提取：功能描述("Returns X")、等价关系("X is equivalent to Y")、条件分支("If A then B")、约束异常("Throws RuntimeError")、行为保证("shares memory")

### 5. example（数组）
- 提取文档中的每个代码示例
- code: 代码原文（完整复制，包括 >>> 提示符）
- source: "文档原文"
- 如果文档没有示例，输出空数组 []

---

输出JSON（不要markdown包裹）：
{{"definition":"...","syntax_constraint":"...","param":{{...}},"functionality":[...],"example":[...]}}"""


def extract_semantics(api_doc: str) -> Dict:
    """Unified 5-category semantic extraction from help message. Uses 80B model."""
    llm = get_llm_client()
    prompt = EXTRACT_PROMPT.format(api_doc=api_doc)
    raw = llm.chat(
        STEP2_ACTIVE_PARAM_ENDPOINT,
        [{"role": "system", "content": EXTRACT_SYSTEM},
         {"role": "user", "content": prompt}],
        timeout=90, max_tokens=4096, step="step2_extract",
    )
    if not raw or not raw.strip():
        return {"definition": "", "syntax_constraint": "", "param": {}, "functionality": [], "example": []}

    cleaned = raw.strip()
    if cleaned.startswith("```"): cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"): cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    import re as _re
    cleaned = _re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', cleaned)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        m = _re.search(r'\{.*\}', cleaned, _re.DOTALL)
        if m:
            try: result = json.loads(_re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', m.group()))
            except: return {"definition": "", "syntax_constraint": "", "param": {}, "functionality": [], "example": []}
        else:
            return {"definition": "", "syntax_constraint": "", "param": {}, "functionality": [], "example": []}

    result.setdefault("definition", "")
    result.setdefault("syntax_constraint", "")
    result.setdefault("param", {})
    result.setdefault("functionality", [])
    result.setdefault("example", [])
    return result


def generate_initial_code(api_name: str, semantic_info: str) -> str:
    """Use LLM to generate an initial test code skeleton."""
    llm = get_llm_client()
    messages = [
        {"role": "system", "content": "你是一个DL库测试代码生成专家，严格按照三步生成简洁可运行的代码。"},
        {"role": "user", "content": f"""
为API {api_name} 生成初始测试代码，严格按照以下三步结构：
1. import DL库
2. 生成输入数据
3. 调用{api_name}
只输出代码，不需要任何注释和解释，代码中必须显式包含如下完整语义：
{semantic_info}
"""},
    ]
    result = llm.chat(
        STEP2_INIT_CODE_ENDPOINT, messages,
        timeout=60, step="step2_partition", api_name=api_name,
    )
    return result.replace("```python", "").replace("```", "").strip() if result else ""


def repair_code(code: str, error: str, api_name: str, semantic_info: str) -> str:
    """Use LLM to repair broken generated code."""
    llm = get_llm_client()
    prompt = f"""修复代码错误。只输出修复后的完整代码,不需要任何注释。
API: {api_name}
语义: {semantic_info}
错误: {error}
代码:
{code}
修复后的代码:"""
    messages = [
        {"role": "system", "content": "你是一个代码修复专家。"},
        {"role": "user", "content": prompt},
    ]
    result = llm.chat(
        STEP2_REPAIR_ENDPOINT, messages,
        timeout=60, step="step2_partition", api_name=api_name,
    )
    return result.replace("```python", "").replace("```", "").strip() if result else code


# ============================================================================
# Pairwise combination
# ============================================================================

def pairwise_interface(input_data: dict) -> dict:
    """
    Apply the AllPairs algorithm to parameter combinations.

    Params with >1 values are combined via pairwise; single-value params
    are fixed. The `api_interaction` list is added as an additional
    dimension.
    """
    param_mapping = input_data.get("param", {}).copy()
    api_interaction = input_data.get("api_interaction", [])
    if not isinstance(api_interaction, list):
        api_interaction = [api_interaction] if api_interaction else []
    param_mapping["api_interaction"] = api_interaction

    # Filter: keep only non-empty list values
    filtered = {}
    for name, vals in param_mapping.items():
        if not isinstance(vals, list):
            vals = [vals] if vals is not None else []
        if len(vals) > 0:
            filtered[name] = vals

    if not filtered:
        return {"combinations": [{}]}

    # Split into multi-value (combine) and single-value (fixed)
    combine_params = {k: v for k, v in filtered.items() if len(v) > 1}
    fixed_params = {k: v[0] for k, v in filtered.items() if k not in combine_params}

    if not combine_params:
        return {"combinations": [fixed_params]}

    if len(combine_params) == 1:
        name = list(combine_params.keys())[0]
        values = list(combine_params.values())[0]
        combinations = [{**fixed_params, name: val} for val in values]
    else:
        names, values = list(combine_params.keys()), list(combine_params.values())
        combinations = [
            {**fixed_params, **dict(zip(names, pairs))}
            for pairs in AllPairs(values)
        ]

    return {"combinations": combinations}


# ============================================================================
# Single-API processor
# ============================================================================

def process_api_doc(api_doc: Dict[str, Any], timeout: int = STEP2_TASK_TIMEOUT) -> Optional[Dict[str, Any]]:
    """
    Process one API document: unified extraction → init code → combinations → result.

    Args:
        api_doc: Dict with 'api_name' and 'help_msg' keys.
        timeout: Maximum seconds for this API.

    Returns:
        Dict with api_name, init_code, constraints, param_partitions, or None.
    """
    api_name = api_doc.get("api_name", "unknown")
    t_start = time.time()

    try:
        # 1. Unified 5-category semantic extraction
        semantics = extract_semantics(api_doc["help_msg"])
        definition = semantics.get("definition", "")
        syntax_constraint = semantics.get("syntax_constraint", "")
        params = semantics.get("param", {})
        functionality = semantics.get("functionality", [])
        examples = semantics.get("example", [])

        # 2. Generate initial test code
        init_code = generate_initial_code(api_name, json.dumps(semantics, ensure_ascii=False))
        if not init_code:
            app_logger.error(f"[Step2] [{api_name}] Empty init_code")
            return None

        # 3. Build param-value combinations (pairwise on param values)
        param_names = list(params.keys())
        if param_names:
            param_values_list = [params[n].get("values", ["default"]) for n in param_names]
            if len(param_names) == 1:
                param_combos = [{param_names[0]: v} for v in param_values_list[0]]
            else:
                total = 1
                for vs in param_values_list: total *= len(vs)
                if total <= 50:
                    from itertools import product
                    param_combos = [dict(zip(param_names, c)) for c in product(*param_values_list)]
                else:
                    param_combos = [dict(zip(param_names, pairs)) for pairs in AllPairs(param_values_list)]
        else:
            param_combos = [{}]

        # 4. Attach functionality context and build final partitions
        example_code = examples[0]["code"] if examples else ""
        partitions = []
        MAX_COMBOS = 5

        if functionality:
            for i, f_item in enumerate(functionality):
                if len(partitions) >= MAX_COMBOS:
                    break
                pc = param_combos[i % len(param_combos)]
                partitions.append({
                    "param_choices": pc,
                    "active_scenario": f_item["scenario"],
                    "active_variations": f_item["variations"],
                    "context": {"definition": definition, "syntax_constraint": syntax_constraint},
                    "example_ref": example_code,
                })
        else:
            for pc in param_combos[:MAX_COMBOS]:
                partitions.append({
                    "param_choices": pc,
                    "context": {"definition": definition, "syntax_constraint": syntax_constraint},
                    "example_ref": example_code,
                })

        if not partitions:
            partitions = [{"param_choices": {}, "context": {"definition": definition, "syntax_constraint": syntax_constraint}, "example_ref": example_code}]

        out_json = {
            "api_name": api_name,
            "init_code": init_code,
            "constraints": syntax_constraint,
            "semantics": semantics,
            "param_partitions": partitions,
        }

        elapsed = time.time() - t_start
        app_logger.info(
            f"[Step2] ✓ {api_name} — {len(partitions)} partitions, {elapsed:.1f}s"
        )

        return out_json

    except json.JSONDecodeError as e:
        app_logger.error(f"[Step2] [{api_name}] JSON parse error: {e}")
        return None
    except Exception as e:
        app_logger.error(f"[Step2] [{api_name}] Unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return None


# ============================================================================
# Thread-safe buffered writer
# ============================================================================

class BufferedWriter:
    """Thread-safe batched writer for JSONL output."""

    def __init__(self, output_file: str, created_file: str,
                 buffer_size: int = STEP2_BUFFER_SIZE,
                 flush_interval: int = STEP2_FLUSH_INTERVAL):
        self.output_file = output_file
        self.created_file = created_file
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval

        self.buffer: list = []
        self.created_cache: Dict[str, bool] = {}
        self.last_flush_time = time.time()
        self.lock = threading.Lock()
        self.written_count = 0

        # Ensure output file exists
        if not os.path.exists(output_file):
            open(output_file, "w", encoding="utf-8").close()

    def write(self, result: Dict[str, Any], api_name: str) -> bool:
        """Write one result; returns False if duplicate."""
        with self.lock:
            if api_name in self.created_cache:
                return False
            self.buffer.append(result)
            self.created_cache[api_name] = True

            if (len(self.buffer) >= self.buffer_size or
                    time.time() - self.last_flush_time >= self.flush_interval):
                self._flush()
            return True

    def _flush(self):
        if not self.buffer:
            return
        try:
            with open(self.output_file, "a", encoding="utf-8") as fout:
                lines = [
                    json.dumps(r, ensure_ascii=False) + "\n"
                    for r in self.buffer
                ]
                fout.writelines(lines)
                fout.flush()
                os.fsync(fout.fileno())
            self._atomic_save_created()
            self.written_count += len(self.buffer)
            app_logger.info(
                f"[Step2] Flushed {len(self.buffer)} records "
                f"(total: {self.written_count})"
            )
            self.buffer = []
            self.last_flush_time = time.time()
        except Exception as e:
            app_logger.error(f"[Step2] Flush error: {e}")

    def _atomic_save_created(self):
        temp_file = self.created_file + ".tmp"
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.created_cache, f, ensure_ascii=False, indent=2)
            os.replace(temp_file, self.created_file)
        except Exception as e:
            app_logger.error(f"[Step2] Save created file error: {e}")
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def close(self):
        with self.lock:
            self._flush()
            app_logger.info(f"[Step2] Writer closed, total: {self.written_count}")


# ============================================================================
# Helpers for reading JSONL
# ============================================================================

def _read_jsonl_api_names(file_path: str) -> Set[str]:
    """Read all api_names from a JSONL file."""
    names = set()
    if not os.path.exists(file_path):
        return names
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if data.get("api_name"):
                    names.add(data["api_name"])
            except json.JSONDecodeError:
                pass
    return names


def _read_jsonl_entries(file_path: str, skip_names: Set[str]) -> Iterator[Dict]:
    """Lazily read JSONL entries, skipping already-processed ones."""
    if not os.path.exists(file_path):
        return
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if data.get("api_name") not in skip_names:
                    yield data
            except json.JSONDecodeError:
                continue


# ============================================================================
# Main step entry point
# ============================================================================

def run_step2(
    help_file: str,
    output_dir: str,
    max_workers: int = STEP2_MAX_WORKERS,
) -> str:
    """
    Execute Step 2: semantic partitioning.

    Args:
        help_file: Path to the help JSONL from Step 1.
        output_dir: Directory for output.
        max_workers: Thread pool size.

    Returns:
        Path to the partition JSONL file.
    """
    ensure_directories()
    lib_name = get_lib_name()
    output_file = os.path.join(output_dir, f"partition_{lib_name}.jsonl")
    created_file = os.path.join(output_dir, f"partition_{lib_name}_created.json")

    app_logger.info(f"[Step2] Input:  {help_file}")
    app_logger.info(f"[Step2] Output: {output_file}")
    app_logger.info(f"[Step2] Workers: {max_workers}")

    # Load state
    created_names = set()
    if os.path.exists(created_file):
        try:
            with open(created_file, "r", encoding="utf-8") as f:
                created_names = set(json.load(f).keys())
        except Exception:
            pass
    output_names = _read_jsonl_api_names(output_file)
    all_processed = created_names | output_names

    app_logger.info(f"[Step2] Already processed: {len(all_processed)} APIs")

    # Initialize writer
    writer = BufferedWriter(output_file, created_file)
    api_gen = _read_jsonl_entries(help_file, all_processed)

    processed = 0
    failed = 0
    skipped = 0
    t_start = time.time()

    # Count total for progress
    total_pending = sum(1 for _ in _read_jsonl_entries(help_file, all_processed))
    stats_logger.step_start("step2_partition", total_pending)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending_futures = {}
        active_tasks = 0
        max_pending = max_workers * 2
        api_iterator = iter(api_gen)

        while True:
            # Replenish task queue
            while active_tasks < max_pending:
                try:
                    api_doc = next(api_iterator)
                    future = executor.submit(process_api_doc, api_doc, STEP2_TASK_TIMEOUT)
                    pending_futures[future] = api_doc
                    active_tasks += 1
                except StopIteration:
                    break

            if not pending_futures:
                break

            # Wait for completed futures
            done = []
            try:
                for future in as_completed(pending_futures, timeout=5):
                    done.append(future)
                    break
            except TimeoutError:
                pass

            if not done:
                for future in list(pending_futures.keys()):
                    if future.done():
                        done.append(future)

            for future in done:
                api_doc = pending_futures.pop(future)
                api_name = api_doc.get("api_name", "unknown")
                active_tasks -= 1

                try:
                    result = future.result(timeout=STEP2_TASK_TIMEOUT)
                    if result is None:
                        failed += 1
                        stats_logger.api_done(
                            step="step2_partition", api_name=api_name,
                            duration_sec=0, success=False, error="No result",
                        )
                    else:
                        success = writer.write(result, api_name)
                        if success:
                            processed += 1
                        else:
                            skipped += 1
                        stats_logger.api_done(
                            step="step2_partition", api_name=api_name,
                            duration_sec=0, success=True,
                        )
                except TimeoutError:
                    app_logger.error(f"[Step2] [{api_name}] Timeout")
                    failed += 1
                except Exception as e:
                    app_logger.error(f"[Step2] [{api_name}] Error: {e}")
                    failed += 1

                # Progress
                if (processed + failed + skipped) % 10 == 0:
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0
                    app_logger.info(
                        f"[Step2] Progress: {processed} ok, {failed} fail, "
                        f"{skipped} skip, {rate:.1f}/s"
                    )

    writer.close()

    total_time = time.time() - t_start
    llm = get_llm_client()
    cost = llm.cost_summary()

    stats_logger.step_end(
        "step2_partition", total_time, processed, failed,
        tokens_in=cost["tokens_in"], tokens_out=cost["tokens_out"],
        cost_usd=cost["cost_usd"],
    )

    app_logger.info(f"[Step2] Complete — {output_file}")
    app_logger.info(f"[Step2] Processed: {processed}, Failed: {failed}, Skipped: {skipped}")

    return output_file
