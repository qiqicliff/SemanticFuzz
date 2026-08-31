"""
Step 2: 5-category semantic extraction (LLM).

Reuses SF/main's extractor (main.semantic_extractor) verbatim so this evaluation
uses the exact same extraction templates/prompts as the rest of the pipeline.

Output schema per API:
    {"api_name": "...", "semantics": {
        "definition": "...", "syntax_constraint": "...",
        "param": {name: {"description","values","source"}},
        "functionality": [{scenario, variations, rationale}],
        "example": [{code, source}]
    }}

Resumable: APIs already present in the extract output are skipped.
"""

import json
import logging
import os
import sys

from . import config
from .llm_util import chat_json, truncate_help

_SF_ROOT = config.SF_ROOT
if _SF_ROOT not in sys.path:
    sys.path.insert(0, _SF_ROOT)

from main.semantic_extractor import (  # noqa: E402
    SEMANTIC_EXTRACTION_SYSTEM,
    SEMANTIC_EXTRACTION_PROMPT,
)

log = logging.getLogger("unit.extract")

EMPTY_SEMANTICS = {
    "definition": "", "syntax_constraint": "",
    "param": {}, "functionality": [], "example": [],
}


def extract_one(api_name: str, help_msg: str):
    """
    Extract the 5-category semantics for one API (via the detailed v2 prompt).

    Returns the semantics dict, or None if the LLM response could not be parsed
    (so the API stays un-recorded and is retried on the next run).
    """
    prompt = SEMANTIC_EXTRACTION_PROMPT.format(help_msg=truncate_help(help_msg, config.HELP_MAX_CHARS))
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
    )
    if parsed is None:
        return None
    sem = dict(EMPTY_SEMANTICS)
    for k in EMPTY_SEMANTICS:
        sem[k] = parsed.get(k, EMPTY_SEMANTICS[k])
    return sem


def _done_names(path: str) -> set:
    """API names already extracted with a NON-EMPTY result (parse failures are
    re-processed)."""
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
    """Run extraction over all help msgs for a library. Returns output path."""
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
    log.info("[%s] extract: %d to process, %d already done", lib, len(apis), len(done))

    def _run(d):
        api_name = d["api_name"]
        sem = extract_one(api_name, d["help_msg"])
        if sem is None:
            return None
        return {"api_name": api_name, "semantics": sem}

    n_ok = 0
    n_fail = 0
    if apis:
        from concurrent.futures import ThreadPoolExecutor, as_completed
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

    log.info("[%s] extract done: %d ok, %d fail", lib, n_ok, n_fail)
    return out_path


def load_extract(lib: str) -> dict:
    """Load extraction results keyed by api_name."""
    files = config.lib_files(lib)
    out = {}
    if not os.path.exists(files["extract"]):
        return out
    with open(files["extract"], encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                out[d["api_name"]] = d.get("semantics", {})
            except json.JSONDecodeError:
                pass
    return out
