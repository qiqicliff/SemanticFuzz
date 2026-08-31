"""
Step 3: Batch LLM-based test code generation.

Reads partition files from Step 2 and generates executable test code
for each parameter combination using LLMs. Results are written to
individual .py files organized by API name.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from .config import (
    ensure_directories, get_lib_name,
    STEP3_MAX_WORKERS, STEP3_API_LEVEL_WORKERS,
    STEP3_CODE_GEN_ENDPOINT,
)
from .llm_client import get_llm_client
from .logger import app_logger, stats_logger


def gen_prompt(api_name: str, init_code: str, param_partition: dict,
               api_constraint: dict = None) -> str:
    """Build the code-generation prompt. Supports both old and new partition formats."""
    # Auto-detect format: new format has 'context' and 'param_choices', old has flat dict
    if isinstance(param_partition, dict) and "context" in param_partition:
        # New format from unified extraction
        ctx = param_partition.get("context", {})
        definition = ctx.get("definition", "")
        syntax_constraint = ctx.get("syntax_constraint", "")
        param_choices = param_partition.get("param_choices", {})
        scenario = param_partition.get("active_scenario", "")
        example_ref = param_partition.get("example_ref", "")

        parts = [f"为 {api_name} 生成一个简洁的、可直接运行的测试代码。\n"]
        if definition:
            parts.append(f"## API功能\n{definition}\n")
        if syntax_constraint:
            parts.append(f"## 约束\n{syntax_constraint}\n")
        if param_choices:
            parts.append(f"## 参数选择\n{json.dumps(param_choices, ensure_ascii=False)}\n")
        if scenario:
            parts.append(f"## 测试场景\n{scenario}\n")
        if init_code:
            parts.append(f"## 参考代码模板\n{init_code}\n")
        if example_ref:
            parts.append(f"## 参考示例\n{example_ref}\n")

        lib = api_name.split(".")[0]
        import_stmt = {"oneflow": "import oneflow as flow", "paddle": "import paddle",
                       "torch": "import torch", "tensorflow": "import tensorflow as tf"}.get(lib, f"import {lib}")
        parts.append(f"## 要求\n1. {import_stmt}\n2. 只输出Python代码，不要解释\n3. 确保可直接运行")
        return "\n".join(parts)
    else:
        # Old format
        dtype_info = {k: v for k, v in param_partition.items() if k != "api_interaction"}
        return (
            f"基于以下初始代码片段，为{api_name}生成核心测试代码：\n\n"
            f"{init_code}\n\n"
            f"要求：\n"
            f"1. 参数类型：{dtype_info}\n"
            f"2. 功能交互：{param_partition.get('api_interaction', '')}\n"
            f"3. 语法约束：{api_constraint or {}}\n\n"
            f"强制要求：\n"
            f"1. 只输出可执行的Python代码片段，禁止任何解释、注释、markdown标记\n"
            f"2. 代码必须简洁，只包含核心测试逻辑\n"
            f"3. 确保语法正确，可直接运行\n"
            f"4. 不要输出任何非代码内容"
        )


def generate_single_code(api_name: str, init_code: str,
                         param_partition: dict, api_constraint: dict = None,
                         max_retries: int = 3) -> str:
    """
    Generate test code for one parameter partition.

    Retries on failure up to max_retries times.
    """
    llm = get_llm_client()
    prompt = gen_prompt(api_name, init_code, param_partition, api_constraint)
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            result = llm.chat(
                STEP3_CODE_GEN_ENDPOINT, messages,
                timeout=60, step="step3_fuzz", api_name=api_name,
            )
            # Clean markdown
            cleaned = result.replace("```python", "").replace("```", "").strip()
            if cleaned:
                return cleaned
        except Exception as e:
            app_logger.warning(
                f"[Step3] [{api_name}] Attempt {attempt + 1}/{max_retries}: {e}"
            )
            time.sleep(1)

    return ""


def save_code(code: str, api_name: str, idx: int, result_dir: str) -> str:
    """Save generated code to file. Returns the file path."""
    code_dir = os.path.join(result_dir, api_name)
    os.makedirs(code_dir, exist_ok=True)
    safe_name = api_name.replace(".", "_")
    filepath = os.path.join(code_dir, f"{safe_name}_{idx}.py")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(code)
    return filepath


def process_single_api(partition_data: dict, result_dir: str,
                       status: dict) -> dict:
    """
    Process one API's partitions: generate code for each.

    Returns:
        {api_name, generated: int, failed: int, duration_sec: float}
    """
    api_name = partition_data["api_name"]
    api_constraint = partition_data.get("constraints", {})
    init_code = partition_data.get("init_code", "")
    partitions = partition_data.get("param_partitions", [])

    if not partitions:
        app_logger.info(f"[Step3] [{api_name}] No partitions, skipping")
        return {"api_name": api_name, "generated": 0, "failed": 0, "duration_sec": 0}

    # Determine which indices need generation
    processed = set(status.get(api_name, {}).get("generated", []))
    to_generate = [
        (i, p) for i, p in enumerate(partitions)
        if i not in processed
    ]

    if not to_generate:
        app_logger.info(f"[Step3] [{api_name}] Already complete, skipping")
        return {"api_name": api_name, "generated": 0, "failed": 0, "duration_sec": 0}

    app_logger.info(
        f"[Step3] [{api_name}] Generating {len(to_generate)}/{len(partitions)} codes..."
    )

    t_start = time.time()
    generated = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=STEP3_MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                generate_single_code, api_name, init_code, p, api_constraint
            ): (i, p)
            for i, p in to_generate
        }

        for future in as_completed(futures):
            i, partition = futures[future]
            try:
                code = future.result()
                if code:
                    save_code(code, api_name, i, result_dir)
                    processed.add(i)
                    generated += 1
                else:
                    failed += 1
            except Exception as e:
                app_logger.error(f"[Step3] [{api_name}] Partition {i}: {e}")
                failed += 1

    elapsed = time.time() - t_start
    stats_logger.api_done(
        step="step3_fuzz", api_name=api_name,
        duration_sec=elapsed, success=(failed == 0),
        error=f"{failed} failures" if failed else "",
    )

    app_logger.info(
        f"[Step3] [{api_name}] Done — {generated} generated, "
        f"{failed} failed, {elapsed:.1f}s"
    )

    return {
        "api_name": api_name,
        "generated": generated,
        "failed": failed,
        "duration_sec": elapsed,
    }


def run_step3(
    partition_file: str,
    output_dir: str,
    max_api_workers: int = STEP3_API_LEVEL_WORKERS,
) -> str:
    """
    Execute Step 3: generate test code from partitions.

    Args:
        partition_file: Path to partition JSONL from Step 2.
        output_dir: Directory for generated test code.
        max_api_workers: Number of APIs to process concurrently.

    Returns:
        Path to the result directory.
    """
    ensure_directories()
    lib_name = get_lib_name()
    result_dir = os.path.join(output_dir, f"test_code_{lib_name}")
    status_file = os.path.join(output_dir, f"step3_status_{lib_name}.json")
    os.makedirs(result_dir, exist_ok=True)

    # Load status
    status = {}
    if os.path.exists(status_file):
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                status = json.load(f)
        except Exception:
            pass

    # Load all partitions
    partitions_list = []
    with open(partition_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    partitions_list.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    app_logger.info(f"[Step3] Loaded {len(partitions_list)} APIs from {partition_file}")
    stats_logger.step_start("step3_fuzz", len(partitions_list))

    t_start = time.time()
    total_generated = 0
    total_failed = 0

    # Process APIs concurrently
    with ThreadPoolExecutor(max_workers=max_api_workers) as executor:
        futures = {
            executor.submit(process_single_api, p, result_dir, status): p
            for p in partitions_list
        }

        for future in as_completed(futures):
            partition = futures[future]
            api_name = partition.get("api_name", "unknown")
            try:
                result = future.result()
                total_generated += result["generated"]
                total_failed += result["failed"]

                # Update status
                if result["generated"] > 0:
                    current = set(status.get(api_name, {}).get("generated", []))
                    new_indices = set(
                        i for i in range(len(partition.get("param_partitions", [])))
                    )
                    status[api_name] = {"generated": sorted(new_indices)}
                    with open(status_file, "w", encoding="utf-8") as f:
                        json.dump(status, f, ensure_ascii=False, indent=2)

            except Exception as e:
                app_logger.error(f"[Step3] [{api_name}] API-level failure: {e}")
                total_failed += 1

    total_time = time.time() - t_start
    llm = get_llm_client()
    cost = llm.cost_summary()

    stats_logger.step_end(
        "step3_fuzz", total_time,
        processed=total_generated, failed=total_failed,
        tokens_in=cost["tokens_in"], tokens_out=cost["tokens_out"],
        cost_usd=cost["cost_usd"],
    )

    app_logger.info(f"[Step3] Complete — {total_generated} files in {result_dir}")
    return result_dir
