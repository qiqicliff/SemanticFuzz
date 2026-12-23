"""Mirror 风格变异：变异阶段的"参数空间"第三维度（LLM 引导）。

迁移自 MirrorFuzz mutate.py 的 3 类结构化变异策略，适配 SF 的融合程序
输入与校验链路：
    mirror_boundary  边界值变异（inf/nan/极大极小整数/边缘常量）
    mirror_type      类型变异（按框架支持的 dtype 列表换参类型）
    mirror_shape     形状维度变异（增删维/同元素数 reshape/空形状/大形状）

与既有两条变异线的关系：
    参数变异（确定性边界，mutation_algorithms.py）——规则化、无 LLM；
    功能变异（func_mutator.py）——意图 + 调用序列维度，LLM；
    本模块（mirror_mutator.py）——参数空间的 LLM 引导变异，能结合目标
    API 语义做确定性规则做不到的取值/类型/形状组合。

物化与执行：
    每 API 至多 3 个变体（每策略 1 个），写为
    mutated_codes_<lib>/<api>__c0/m_<strategy>.py，与参数/功能变体
    同目录 -> fused_fuzz 零改动复用。策略与描述记录 m_meta.jsonl。

校验管道（每个变体）：ast.parse 可解析 -> 词边界匹配到目标 API 调用
    -> 与原程序非空差异 -> 长度 <= MAX_LINES。

开关：config.MIRROR_MUTATION（默认开，SF_MIRROR_MUTATE=0 关闭）。
"""

import ast
import json
import os

import config
import fused_fuzz
from fused_fuzz import touch_progress
from func_mutator import _api_called, MAX_LINES
from llm_util import chat_json, compact_blobs, restore_blobs
from logger import logger

MIRROR_SYSTEM = (
    "你是深度学习库模糊测试专家，基于参数空间变异对测试程序做变换："
    "只改变参数的取值/类型/张量形状，不改变 API 的调用语义与调用序列，"
    "不新增不存在的 API。目标是触发边界条件与类型/形状相关的异常路径。"
)

_STRATEGIES = {
    "boundary": """Apply BOUNDARY VALUE mutation on the target API in the code below.

Insert edge-case values into one or more inputs, such as:
- Special floats: float('inf'), float('-inf'), float('nan')
- Extremely large/small integers: -2**31, 2**63-1
- Typical edge constants: -1, 0, 1
Keep everything else (call sequence, API semantics) unchanged.""",

    "type": """Apply TYPE mutation on the target API in the code below.

Randomly change the dtype of one or more tensor parameters (e.g. float32
-> float16, int64 -> bool, float -> complex64), using only dtypes supported
by the framework in the code. Keep everything else unchanged.""",

    "shape": """Apply SHAPE/DIMENSION mutation on the target API in the code below.

Modify tensor shapes by:
- Adding/removing dimensions, or reshaping with the same total elements
- Injecting empty shapes ([]), scalars, or large shapes like [1024, 1024]
Keep everything else unchanged.""",
}

MIRROR_PROMPT = """{strategy}

Framework: {framework}
Target API: {api}

Original test program:
{seed}

硬性要求：
- 输出完整可独立运行的 python 文件（含必要 import）；
- 必须保留对目标 API 的真实调用，调用序列与语义不变；
- 只做上述一类参数空间变换，不改动其他逻辑；
- 语法必须合法，不要伪代码、不要占位注释。

只输出 JSON 对象：{{"code": "<mutated code>"}}"""


def _mirror_variant(api_name, seed_code, strategy, framework, endpoint):
    """单策略 LLM 变异；返回代码文本或 None（失败/无效）。"""
    # 2026-11-18：长 base64 字面量先压成哨兵再给 LLM（防复述损坏 →
    # JSON 解析失败重试循环；tf.raw_ops.Decode* 系列 3 连败的根因）。
    seed_c, blobs = compact_blobs(seed_code)
    prompt = MIRROR_PROMPT.format(
        strategy=_STRATEGIES[strategy], framework=framework, api=api_name,
        seed=seed_c[:6000])
    touch_progress()
    # 2026-11-19：timeout 240→90 + retries 1→0。镜像变异是 3-5 行小改写，
    # 90s 足够；网关降级期 240s×3 重试会让单 API 烧 12min、8 线程齐卡时
    # 拖垮心跳（direct/tf worker 07:32 被 30min 看门狗杀即此模式）。
    data = chat_json(endpoint, MIRROR_SYSTEM, prompt, api_name=api_name,
                     step=f"mirror_{strategy}", max_tokens=8192,
                     timeout=90, retries=1)
    touch_progress()
    code = (data or {}).get("code")
    if not isinstance(code, str) or not code.strip():
        return None
    code = restore_blobs(code.strip(), blobs)
    # 校验：可解析 + 仍调用目标 API + 有实质差异 + 行数上限
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    if not _api_called(code, api_name):
        return None
    if len(code.splitlines()) > MAX_LINES:
        return None
    if len(code.splitlines()) == len(seed_code.splitlines()):
        if code == seed_code.strip():
            return None
    return code


def mirror_mutate_api(api_name, seed_code, out_dir, result_dir,
                      framework="pytorch", endpoint=None):
    """物化 Mirror 风格变体到 out_dir（m_<strategy>.py）并提交融合。

    返回物化数量；幂等（目录已有 mirror_*.py 则跳过）。
    """
    endpoint = endpoint or config.FUNC_MUTATE_ENDPOINT
    strategies = list(_STRATEGIES)
    n_written = 0
    meta_lines = []
    for strategy in strategies:
        path = os.path.join(out_dir, f"m_{strategy}.py")
        if os.path.exists(path):
            continue
        try:
            code = _mirror_variant(api_name, seed_code, strategy,
                                   framework, endpoint)
        except Exception as e:
            logger.warning(f"[mirror] {api_name}/{strategy} 失败: {e}")
            continue
        if not code:
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(code if code.endswith("\n") else code + "\n")
        n_written += 1
        meta_lines.append({"file": os.path.basename(path), "api": api_name,
                           "strategy": strategy,
                           "desc": f"Mirror {strategy} 变异"})
        logger.debug(f"[mirror] {api_name}/{strategy} -> {path}")
    if meta_lines:
        with open(os.path.join(out_dir, "m_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for rec in meta_lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if n_written:
        fused_fuzz.submit_fused(out_dir, result_dir)
    return n_written
