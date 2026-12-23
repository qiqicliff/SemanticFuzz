"""
参数划分构建：语义分解结果 -> 全组合 + 语法剪枝 -> 参数划分 jsonl。

对每个 API：
    1. 语义信息（definition / syntax_constraint / param 取值）拼装 init_code
       生成的语义上下文（LLM，可失败容忍）；
    2. 参数维度 = 折叠 same-dtype 组后的独立维度，枚举满足语法有效性谓词
       Phi 的参数赋值（全组合 + 语法剪枝，见 recombine/prune）；
    3. 功能维度 = 去重后的 functionality 场景（api_interaction）；
    4. 每条参数划分 = {参数: 取值, ..., "api_interaction": 场景}，
       数量上限 MAX_PARTITIONS_PER_API（计数阶段不受影响，仍精确）。

输出（output/{lib}_partition.jsonl，可续跑）：
    {"api_name", "init_code", "constraints", "param_partitions",
     "cardinalities", "full_count", "valid_count"}
"""

import json
import logging
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional, Set

import config
import step5_combos as combos_mod
from recombine import (cardinalities, dedup_functionality, full_count,
                       param_value_lists)
from prune import enumerate_valid_param_assignments
from step2_extract import load_extract
from step1_help import extract_enum_overrides, load_help
from utils import generate_initial_code

log = logging.getLogger("sf.partition")

try:
    import orjson as orjson
    JSON_OPTS = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY
except ImportError:
    import json as orjson
    JSON_OPTS = None
    print("[WARNING] orjson未安装，使用标准库json（性能较低）")


def _dumps(obj) -> str:
    if JSON_OPTS:
        return orjson.dumps(obj, option=JSON_OPTS).decode('utf-8')
    return orjson.dumps(obj, ensure_ascii=False)


def _loads(text):
    return orjson.loads(text)


def _semantic_info(api_name: str, semantics: dict, param_vs: dict) -> str:
    """init_code 生成的语义上下文（约束 + 参数取值空间）。

    消融（SF_ABLATE）：按省略的语义单元屏蔽对应字段，只影响 LLM 输入，
    不改变组合枚举结构（各变体生成相同数量的测试程序）。
    """
    import ablate
    drop = ablate.ablate_units()
    info = {
        "definition": semantics.get("definition", ""),
        "constraints": ("" if "c" in drop
                        else semantics.get("syntax_constraint", "")),
        "param": {} if "p" in drop else param_vs,
    }
    return json.dumps(info, ensure_ascii=False)


def process_api(api_name: str, semantics: dict, decompose: dict,
                help_msg: str = "", gen_init_code: bool = True) -> Optional[Dict[str, Any]]:
    """
    处理单个 API：全组合 + 语法剪枝 -> 参数划分。

    失败返回 None（不中断整体流程）。
    """
    start_time = time.time()
    try:
        decompose = decompose or {}
        # 确定性的文档枚举提取（与 run_combos 计数阶段同口径）：
        # 文档 "one of ..." 的显式枚举覆盖 LLM 分解值，保证计数与枚举一致
        overrides = extract_enum_overrides(
            help_msg, list((semantics.get("param") or {}).keys()))
        if overrides:
            decompose = {**decompose,
                         "param": {**(decompose.get("param") or {}), **overrides}}
        compat = decompose.get("compatibility") or {}
        param_vs = param_value_lists(semantics, decompose)

        cards = cardinalities(semantics, decompose)
        fc = full_count(cards)

        # 有效参数赋值枚举（全组合 + 语法剪枝；数量上限只约束枚举面）
        assignments, pruned, truncated = enumerate_valid_param_assignments(
            semantics, decompose, compat, help_msg,
            max_assignments=config.MAX_PARTITIONS_PER_API)

        # 功能维度：去重 functionality 场景（api_interaction）。携带文档
        # 原文（variations），使 generate 的 gen_prompt 在"功能交互"行
        # 能直接看到文档依据——分解严格依据文档的原则延伸到代码生成。
        interactions = []
        for f in dedup_functionality(semantics):
            scenario = f.get("scenario") or " ".join(f.get("variations") or [])
            doc_text = " | ".join(
                v for v in (f.get("variations") or []) if v)[:300]
            interactions.append(
                f"{scenario}（文档原文：{doc_text}）" if doc_text else scenario)
        if not interactions:
            interactions = [""]

        # 全组合：参数赋值 × 功能场景
        param_partitions = []
        for scenario in interactions:
            for assign in assignments:
                combo = dict(assign)
                combo["api_interaction"] = scenario
                param_partitions.append(combo)
            if len(param_partitions) >= config.MAX_PARTITIONS_PER_API:
                break
        param_partitions = param_partitions[:config.MAX_PARTITIONS_PER_API]
        # 兜底：划分全空（无参数/分解缺失/语义退化）也必须给出至少一个
        # 默认划分——generate 对空 param_partitions 静默跳过，该 API 将永远
        # 没有种子（PT 曾因此漏测 317 个 API）。空 dict 对 gen_prompt 合法
        # （"参数类型: {}"），LLM 自由生成一个合理测试。
        if not param_partitions:
            param_partitions = [{}]

        # init_code（LLM，可失败容忍）
        init_code = ""
        if gen_init_code:
            try:
                init_code = generate_initial_code(
                    api_name, _semantic_info(api_name, semantics, param_vs)) or ""
            except Exception as e:
                log.warning("[%s] generate_initial_code 失败: %s", api_name, e)

        non_param_factor = cards["d"] * cards["c"] * cards["f"] * cards["e"]
        valid_count = non_param_factor * combos_mod.valid_param_assignments(
            semantics, decompose, compat, help_msg)[0]

        out_json = {
            "api_name": api_name,
            "init_code": init_code,
            "constraints": semantics.get("syntax_constraint", ""),
            "param_partitions": param_partitions,
            "cardinalities": cards,
            "full_count": fc,
            "valid_count": valid_count,
        }

        elapsed = time.time() - start_time
        if elapsed > 10:
            log.info("[SLOW] [%s] 处理耗时: %.2fs", api_name, elapsed)
        return out_json

    except Exception as e:
        log.error("[%s] 未预期的异常: %s: %s\n%s",
                  api_name, type(e).__name__, e, traceback.format_exc())
        return None


def _existing_names(path: str) -> Set[str]:
    names = set()
    if not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                names.add(json.loads(line).get("api_name"))
            except (json.JSONDecodeError, AttributeError):
                continue
    return names


def build_partitions(lib: str, max_workers: int = None,
                     gen_init_code: bool = True) -> str:
    """
    为一个库的所有已提取 API 构建参数划分。返回输出路径。
    可续跑：已出现在输出文件中的 API 会被跳过。
    """
    files = config.lib_files(lib)
    out_path = files["partition"]
    done = _existing_names(out_path)
    workers = max_workers or config.MAX_WORKERS
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    extracts = load_extract(lib)
    decomposes = combos_mod.load_decompose(decompose_path=files["decompose"])
    help_msgs = load_help(lib)

    todo = [(name, sem) for name, sem in sorted(extracts.items())
            if name not in done]
    log.info("[%s] partition: %d 待处理, %d 已完成", lib, len(todo), len(done))

    n_ok = 0
    n_fail = 0
    total_partitions = 0
    lock = threading.Lock()

    with open(out_path, "a", encoding="utf-8") as fout:
        def _write(rec: dict):
            nonlocal n_ok, n_fail, total_partitions
            with lock:
                fout.write(_dumps(rec) + "\n")
                fout.flush()
                n_ok += 1
                total_partitions += len(rec.get("param_partitions") or [])

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(process_api, name, sem, decomposes.get(name) or {},
                          help_msgs.get(name, ""), gen_init_code): name
                for name, sem in todo
            }
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:
                    log.error("[%s] 任务异常: %s", name, e)
                    n_fail += 1
                    continue
                if rec is None:
                    n_fail += 1
                    continue
                _write(rec)

    log.info("[%s] partition 完成: %d 成功, %d 失败, 共 %d 条参数划分",
             lib, n_ok, n_fail, total_partitions)
    return out_path


def load_partitions(lib: str, partition_path: str = None) -> list:
    """加载参数划分记录列表。"""
    files = config.lib_files(lib)
    path = partition_path or files["partition"]
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lib = sys.argv[1] if len(sys.argv) > 1 else "pytorch"
    build_partitions(lib)
