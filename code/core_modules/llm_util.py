"""
LLM 辅助：健壮 JSON 解析 + 解析失败重试的 chat 封装
（与 evaluate/unit/llm_util.py 行为一致，端点走 global_config.ENDPOINTS）。
"""

import json
import logging
import re
from typing import Optional

from global_config import chat_endpoint

log = logging.getLogger("sf.llm")

# 2026-11-18：长高熵字符串字面量（base64 图像/二进制数据）压缩。
# 背景：tf.raw_ops.DecodeJpeg/ExtractJpegShape/DecodeImage 等 API 的种子
# 98% 是一个 4KB 的 base64 JPEG——LLM 无法可靠地"复制"这种长字符串，
# 复述时会截断/损坏 → JSON 输出反复解析失败（mirror 3 连败重试循环）。
# 方案：提示词里把长字面量内容换成短哨兵（代码仍合法），LLM 基于哨兵
# 正常改写，返回后把哨兵原样还原回真实数据（逐字节一致，语义不变）。
_BLOB_RE = re.compile(r"([\'\"])([A-Za-z0-9+/=]{500,})\1")


def compact_blobs(code: str):
    """把 >500 字符的 base64 类字符串字面量内容替换为哨兵（保留引号）。

    种子在提示词里仍保持合法 Python；LLM 基于哨兵改写后由 restore_blobs
    还原。返回 (压缩后代码, {哨兵: 原字面量含引号})。
    """
    blobs = {}

    def _sub(m):
        key = "__BLOB_%d__" % len(blobs)
        blobs[key] = m.group(0)  # 含引号的完整原字面量
        return m.group(1) + key + m.group(1)  # 保留引号，代码仍合法

    return _BLOB_RE.sub(_sub, code), blobs


def restore_blobs(code: str, blobs: dict) -> str:
    """把哨兵还原回原始字面量（带引号/裸键都处理；幂等）。"""
    for k, v in blobs.items():
        for q in ('"', "'"):
            code = code.replace(q + k + q, v)
        code = code.replace(k, v)
    return code


def _strip_control(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)


def _strip_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _remove_trailing_commas(text: str) -> str:
    """去掉闭合 } / ] 前的逗号（LLM 常见笔误）。"""
    return re.sub(r",(\s*[}\]])", r"\1", text)


_JSON_ESCAPE_CHARS = set('"\\/bfnrtu')


def _repair_invalid_escapes(text: str) -> str:
    """
    修复非法 JSON 转义序列。

    DL 文档字符串充满 LaTeX 反斜杠（\\alpha、\\sum、\\cdot、\\ell、\\frac...）。
    LLM 原样复制而未加倍反斜杠时，``\\a`` / ``\\s`` / ``\\c`` 成为非法 JSON
    转义。这里把每个后面不跟合法 JSON 转义字符的反斜杠改成
    ``\\c`` -> ``\\\\c``（字面反斜杠+字符），已合法的转义保持不变。
    """
    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            c = text[i + 1]
            if c == "u" and not re.fullmatch(r"[0-9a-fA-F]{4}", text[i + 2:i + 6]):
                # \unit / \underline 这类 LaTeX 命令不是合法的 \uXXXX 转义
                out.append("\\\\u")
                i += 2
                continue
            if c in _JSON_ESCAPE_CHARS:
                out.append("\\" + c)
            else:
                out.append("\\\\" + c)
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def truncate_help(help_msg: str, max_chars: int) -> str:
    """截断过长帮助信息（保留头部：签名 + 参数）。"""
    if not help_msg or len(help_msg) <= max_chars:
        return help_msg
    return help_msg[:max_chars] + "\n\n...[文档过长，已截断]"


def _extract_json(raw: str) -> Optional[dict]:
    """解析可能带 markdown 包裹 / 轻度畸形的 JSON 字符串。"""
    if not raw:
        return None
    cleaned = _strip_control(_strip_fences(raw))

    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])

    for cand in candidates:
        fixed = _repair_invalid_escapes(cand)
        for candidate in (fixed, _remove_trailing_commas(fixed)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    return None


_RETRY_NUDGE = "只输出JSON对象本身，不要任何解释、不要markdown代码块、不要多余文字。"


def chat_json(
    endpoint: str,
    system: str,
    user_prompt: str,
    *,
    api_name: str = "",
    step: str = "",
    max_tokens: int = 4096,
    timeout: int = 120,
    temperature: float = 0.0,
    retries: int = 2,
) -> Optional[dict]:
    """
    发送 chat completion 并把响应解析为 JSON 对象。

    解析失败时附带更严格的"只输出 JSON"提示重试，全部失败才放弃。
    temperature 默认 0.0（与论文"Set the LLM temperature to 0 to eliminate
    randomness"一致）。

    全部尝试失败返回 None，由调用方记录失败并继续。
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(retries + 1):
        raw = chat_endpoint(endpoint, messages, timeout=timeout,
                            max_tokens=max_tokens, temperature=temperature,
                            step=step)
        if raw and raw.strip():
            parsed = _extract_json(raw)
            if parsed is not None:
                return parsed
        if attempt < retries:
            log.warning("[%s] %s JSON 解析失败（第 %d/%d 次），重试",
                        step, api_name, attempt + 1, retries)
            messages.append({"role": "user", "content": _RETRY_NUDGE})

    log.warning("[%s] %s JSON 解析在 %d 次尝试后失败", step, api_name, retries + 1)
    return None


def chat_text(endpoint: str, user_prompt: str, *, system: str = "",
              max_tokens: int = 2048, timeout: int = 120,
              temperature: float = 0.0) -> str:
    """纯文本 chat（代码生成用）；剥离 markdown 代码围栏。

    temperature 默认 0.0（与论文"temperature 0 可复现"口径一致）。
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_prompt})
    raw = chat_endpoint(endpoint, messages, timeout=timeout,
                        max_tokens=max_tokens, temperature=temperature)
    return strip_code_fences(raw or "")


def strip_code_fences(code: str) -> str:
    """去掉 ```python ... ``` 围栏。"""
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].lstrip()
    elif code.startswith("```"):
        code = code.split("\n", 1)[-1].lstrip()
    if code.endswith("```"):
        code = code[:-3].rstrip()
    return code
