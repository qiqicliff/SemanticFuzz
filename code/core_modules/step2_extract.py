"""
Step 2: 5 类语义提取（LLM）。

输出 schema（每个 API 一行）:
    {"api_name": "...", "semantics": {
        "definition": "...", "syntax_constraint": "...",
        "param": {name: {"description","values","source"}},
        "functionality": [{scenario, variations, rationale}],
        "example": [{code, source}]
    }}

可续跑：已出现在提取输出中的 API 会被跳过（解析失败的空结果会重试）。
"""

import json
import logging
import os

import config
from llm_util import chat_json, truncate_help
from semantic_extractor import (
    SEMANTIC_EXTRACTION_SYSTEM,
    SEMANTIC_EXTRACTION_PROMPT,
)

log = logging.getLogger("sf.extract")

EMPTY_SEMANTICS = {
    "definition": "", "syntax_constraint": "",
    "param": {}, "functionality": [], "example": [],
}


def extract_one(api_name: str, help_msg: str):
    """
    提取单个 API 的 5 类语义（经详细 v2 提示词）。

    LLM 响应无法解析时返回 None（该 API 不落盘，下次运行重试）。
    """
    prompt = SEMANTIC_EXTRACTION_PROMPT.format(
        help_msg=truncate_help(help_msg, config.HELP_MAX_CHARS))
    prompt += ("\n\n【JSON合法性要求】输出必须是合法 JSON；文档中的 LaTeX 反斜杠"
               "（如 \\alpha、\\sum、\\frac）在 JSON 字符串里必须写成双反斜杠 "
               "\\\\alpha、\\\\sum、\\\\frac，否则 JSON 无法解析。")
    prompt += ("\n\n【严格性原则】只提取文档中明确写出的内容，绝不推断或枚举文档里"
               "不存在的信息。functionality 只提取 API 的**核心功能行为**（通常 1~5 条，"
               "如 \"Returns X\" / \"Computes Y\"），**不要把类的方法列表逐条当成功能**"
               "（类的方法 cpu/cuda/... 是独立 API，不是本 API 的功能）。"
               "如果 API 是 class（文档开头写 \"class X\"），**只提取类本身/构造函数"
               " __init__ 的参数，不要提取该类各方法（如 .backward()/.stft()）的参数**"
               "——方法的参数属于独立 API。")
    parsed = chat_json(
        config.EXTRACT_ENDPOINT, SEMANTIC_EXTRACTION_SYSTEM, prompt,
        api_name=api_name, step="step2_extract",
        max_tokens=config.EXTRACT_MAX_TOKENS, timeout=config.EXTRACT_TIMEOUT,
        retries=4,
    )
    if parsed is None:
        return None
    sem = dict(EMPTY_SEMANTICS)
    for k in EMPTY_SEMANTICS:
        sem[k] = parsed.get(k, EMPTY_SEMANTICS[k])
    return sem


def _done_names(path: str) -> set:
    """已有非空结果的 API（解析失败的空结果会被重处理）。"""
    names = set()
    if not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line.strip())
                sem = d.get("semantics") or {}
                nonempty = (sem.get("definition") or sem.get("syntax_constraint")
                            or sem.get("param") or sem.get("functionality")
                            or sem.get("example"))
                if nonempty:
                    names.add(d.get("api_name"))
            except json.JSONDecodeError:
                pass
    return names


def _iter_help(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def extract_all(lib: str, max_workers: int = None) -> str:
    """对一个库的所有帮助信息运行提取。返回输出路径。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    files = config.lib_files(lib)
    out_path = files["extract"]
    done = _done_names(out_path)
    workers = max_workers or config.MAX_WORKERS
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    apis = []
    seen = set(done)
    for d in _iter_help(files["help"]):
        name = d.get("api_name")
        if name and name not in seen:
            seen.add(name)
            apis.append(d)
    log.info("[%s] extract: %d 待处理, %d 已完成", lib, len(apis), len(done))

    def _run(d):
        api_name = d["api_name"]
        sem = extract_one(api_name, d["help_msg"])
        if sem is None:
            return None
        return {"api_name": api_name, "semantics": sem}

    n_ok = 0
    n_fail = 0
    if apis:
        with open(out_path, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run, d): d for d in apis}
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        n_fail += 1
                        continue
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_ok += 1

    log.info("[%s] extract 完成: %d 成功, %d 失败", lib, n_ok, n_fail)
    return out_path


def load_extract(lib: str, extract_path: str = None) -> dict:
    """按 api_name 加载提取结果。"""
    files = config.lib_files(lib)
    out = {}
    path = extract_path or files["extract"]
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                out[d["api_name"]] = d.get("semantics", {})
            except json.JSONDecodeError:
                pass
    return out
