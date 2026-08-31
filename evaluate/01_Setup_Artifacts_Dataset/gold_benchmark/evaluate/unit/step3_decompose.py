"""
Step 3: documented value-space enumeration + compatibility annotation (LLM).

Enumerates each parameter's value space at the granularity the DOCUMENT itself
states — "文档写什么就是什么":

    - doc writes only "Tensor" / "Number" / "int" / "bool" (no subtypes)
        -> ["Tensor"] / ["Number"] / ["int"] / ["bool"]  (do NOT expand)
    - doc explicitly lists subtypes ("dtype 为 double 或 float")
        -> ["Tensor:double", "Tensor:float"]              (expand to the listed ones ONLY)
    - doc writes "optional" / "default None"
        -> add "None" to the value list
    - doc writes concrete values ("padding ∈ {valid, same}")
        -> enumerate those

Subtypes are NEVER invented: no "Tensor:double/float/int/complex/bool" grid, no
"int:int32/int64" expansion, unless the doc states them.

The same call also annotates the compatibility constraints used by Step 5 to
build the pruning predicate Phi(c); every `value` must be quoted verbatim from
the enumerated param values.

Output schema per API:
    {"api_name", "param": {name: [values...]}, "compatibility": {…}}
"""

import json
import logging
import os

from . import config
from .llm_util import chat_json, truncate_help

log = logging.getLogger("unit.decompose")

DECOMPOSE_SYSTEM = """你是一个DL库API语义取值空间与参数类型绑定分析专家。严格依据文档：枚举每个参数的文档取值空间，并重点识别"参数类型绑定"（Must have the same type as X）关系。只写文档明确写出的内容，绝不编造。"""

DECOMPOSE_PROMPT = """请根据API文档与已提取语义，完成三项任务，输出严格JSON（不要用markdown代码块包裹）。

## API文档
{help_msg}

## 已提取语义
{semantics_json}

---

## 任务一：参数取值空间枚举（param）
对每个参数，枚举**文档明确写出的取值**，严格遵循"文档写什么就是什么"：
- 文档只写类型名、未列出具体子类型 → 填该类型名本身。例如 "Number" → ["Number"]、"int" → ["int"]、"Tensor" → ["Tensor"]、"str" → ["str"]。
- **bool 参数 → 填 ["bool"]**（文档写的是类型名 bool，不是取值 True/False，不展开）。
- 文档明确列出子类型 → 用 "大类:子类" 枚举文档列出的那些。例如文档写 "dtype 为 double 或 float" → ["Tensor:double","Tensor:float"]；写 "Must be one of the following types: float32, float64, int32, ..." → 逐个枚举文档列出的每个类型（如 ["Tensor:float32","Tensor:float64","Tensor:int32",...]）。**只列文档明确写出的子类，绝不补充未提及的**（不要自行补 complex/bool/int32/int64 等）。
- 文档写 "optional" 或 "default None" → **忽略 None**（optional 不是语义取值，不要加入取值列表）。
- 文档写具体取值（如 padding ∈ {{"valid","same"}}）→ 枚举文档列出的取值。
- **同义拼写合并**：文档写 "int or tuple or list" 等同义拼写时，只填一个主类型（如 ["int"]）；"string or callable" → ["string"]。不要把同一角色的多种拼写当成多个取值。
- **如果 API 是 class，只枚举类本身/构造函数 __init__ 的参数，不要枚举该类各方法（.backward()/.stft()）的参数。**
- 没有参数时输出空对象 {{}}。

## 任务二：参数类型绑定分析（same_dtype）—— 最关键，必须仔细
**重点检测"参数类型绑定"**：当文档写 "Must have the same type as X"、"same dtype as X"、"Must be of the same type as X"、"Must have the same type as `X`" 等表述时，表示该参数的类型被**绑定**到 X——一旦 X 的类型确定，该参数必须与之**完全相同**，绝不能把它们当独立维度分别枚举。

例如文档写：
  grad: A Tensor. Must be one of the following types: float32, float64, int32, ...
  lr: A Tensor. Must have the same type as grad.
  l1: A Tensor. Must have the same type as grad.
  l2: A Tensor. Must have the same type as grad.
→ grad 是**主维度**，lr/l1/l2 都绑定到 grad，应把它们归入同一个 same_dtype 组：
  "same_dtype": [["grad","lr","l1","l2"]]

规则：
- 把所有"same type as X / same dtype as X"的参数与 X 归入**同一个** same_dtype 组。
- 一组里可以有多条绑定链：A same type as B，C same type as B → ["A","B","C"]。
- 只在文档明确写出该绑定时才标注；没有绑定关系就输出空数组 []。
- 任务一里绑定的参数仍可各自枚举取值（它们能取的子类相同），任务二负责把它们折叠。

## 任务三：其他兼容性约束（compatibility 其余字段）
1. incompatible_pairs（数组的数组）：文档明确写出的互斥组合。每个元素是 [[{{"param":"A","value":"..."}},{{"param":"B","value":"..."}}]]，表示这些取值不能同时出现。不确定是否报错就不标。
2. dependencies（对象数组）：文档明确写出的参数依赖。例如 "if dim is None then keepdim must be False" → {{"if":{{"param":"dim","value":"None"}},"then":{{"param":"keepdim","values":["bool:False"]}}}}。
3. value_ranges（对象数组）：文档明确写出的值域约束，如 [{{"param":"dim","constraint":"-N-1 <= dim < N"}}]。
没有就输出空数组 []。

## 输出JSON格式（不要markdown包裹）
{{"param": {{"参数名": ["取值1","取值2"]}}, "compatibility": {{"same_dtype": [["param1","param2"]], "incompatible_pairs": [], "dependencies": [], "value_ranges": []}}}}"""


def _iter_extract(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _existing_names(path: str) -> set:
    names = set()
    if not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                names.add(json.loads(line.strip()).get("api_name"))
            except json.JSONDecodeError:
                pass
    return names


def decompose_one(api_name: str, help_msg: str, semantics: dict) -> dict:
    """Enumerate documented value space + annotate compatibility. Returns record or None."""
    prompt = DECOMPOSE_PROMPT.format(
        help_msg=truncate_help(help_msg, config.HELP_MAX_CHARS),
        semantics_json=json.dumps(semantics, ensure_ascii=False, indent=1),
    )
    parsed = chat_json(
        config.DECOMPOSE_ENDPOINT, DECOMPOSE_SYSTEM, prompt,
        api_name=api_name, step="step3_decompose",
        max_tokens=config.DECOMPOSE_MAX_TOKENS, timeout=config.DECOMPOSE_TIMEOUT,
    )
    if parsed is None:
        return None

    record = {
        "api_name": api_name,
        "param": parsed.get("param", {}) or {},
        "compatibility": parsed.get("compatibility", {}) or {},
    }
    for k in ("same_dtype", "incompatible_pairs", "dependencies", "value_ranges"):
        if not isinstance(record["compatibility"].get(k), list):
            record["compatibility"][k] = []
    return record


def decompose_all(lib: str, max_workers: int = None) -> str:
    """Decompose every extracted API for a library. Returns output path."""
    files = config.lib_files(lib)
    out_path = files["decompose"]
    done = _existing_names(out_path)
    workers = max_workers or config.MAX_WORKERS
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    todo = []
    seen = set(done)
    for d in _iter_extract(files["extract"]):
        name = d.get("api_name")
        if name and name not in seen:
            seen.add(name)
            todo.append(d)
    log.info("[%s] decompose: %d to process, %d already done", lib, len(todo), len(done))

    n_ok = 0
    n_fail = 0
    if todo:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _run(d):
            return decompose_one(d["api_name"], d.get("help_msg", ""), d.get("semantics", {}))

        with open(out_path, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run, d): d for d in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        n_fail += 1
                        continue
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_ok += 1

    log.info("[%s] decompose done: %d ok, %d fail", lib, n_ok, n_fail)
    return out_path


def load_decompose(lib: str) -> dict:
    """Load decomposition results keyed by api_name."""
    files = config.lib_files(lib)
    out = {}
    if not os.path.exists(files["decompose"]):
        return out
    with open(files["decompose"], encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                out[d["api_name"]] = d
            except json.JSONDecodeError:
                pass
    return out
