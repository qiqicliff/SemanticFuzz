"""
Prompt builders for the controlled hallucination experiment.

Three generation conditions (matched on API / model / decoding / #generations):
  - semantic  (S): SemanticFuzz — decomposed + recombined semantic units
  - direct    (D): non-semantic baseline — raw help text, no decomposition
  - zeroshot  (Z): zero-shot baseline — API name only, no documentation

Plus the blinded dual-annotator classification prompt and the annotation rubric.
"""

import json
from . import config

# ============================================================================
# Semantic extraction prompt (reused from evaluate.semantic_eval, kept identical)
# ============================================================================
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


# ============================================================================
# Generation prompts (three matched conditions)
# ============================================================================

def _import_stmt(lib: str) -> str:
    # `lib` is the first dotted component of the API name (torch/tensorflow/oneflow/paddle).
    return {"torch": "import torch", "tensorflow": "import tensorflow as tf",
            "oneflow": "import oneflow as flow", "paddle": "import paddle"}.get(lib, f"import {lib}")


def build_semantic_prompt(api_name: str, combo: dict, help_msg: str = "") -> str:
    """Condition S — SemanticFuzz: raw documentation PLUS the decomposed+recombined
    semantic units (additive). Keeping the raw doc makes the comparison with `direct`
    fair: the only difference is the ADDED structured decomposition, so any change in
    hallucination is attributable to the semantic structuring itself."""
    lib = api_name.split(".")[0]
    ctx = combo.get("context", {})
    definition = ctx.get("definition", "")
    constraint = ctx.get("syntax_constraint", "")
    param_choices = combo.get("param_choices", {})
    scenario = combo.get("active_scenario", "")
    example_ref = combo.get("example_ref", "")

    parts = [f"为 {api_name} 生成可运行的API调用代码。\n"]
    if help_msg:
        parts.append("## API文档（原始）\n" + help_msg.strip() + "\n")
    parts.append("## 语义分解（结构化指导）\n")
    if definition:
        parts.append(f"- 功能定义: {definition}\n")
    if scenario:
        parts.append(f"- 功能场景: {scenario}\n")
    if param_choices:
        parts.append(f"- 参数: {json.dumps(param_choices, ensure_ascii=False)}\n")
    if constraint:
        parts.append(f"- 语法约束: {constraint}\n")
    if example_ref:
        parts.append(f"- 代码参考:\n```python\n{example_ref}\n```\n")
    parts.append(f"## 输出\n1. {_import_stmt(lib)}\n2. 只输出可执行Python代码，不要解释\n3. 直接调用{api_name}，确保语法正确")
    return "\n".join(parts)


def build_direct_prompt(api_name: str, help_msg: str) -> str:
    """Condition D — non-semantic baseline: raw documentation, no decomposition."""
    lib = api_name.split(".")[0]
    parts = [f"为 {api_name} 生成可运行的API调用代码。\n"]
    parts.append("## API文档\n" + (help_msg or "").strip() + "\n")
    parts.append(f"## 输出\n1. {_import_stmt(lib)}\n2. 只输出可执行Python代码，不要解释\n3. 直接调用{api_name}，确保语法正确")
    return "\n".join(parts)


def build_zeroshot_prompt(api_name: str) -> str:
    """Condition Z — zero-shot baseline: API name only, no documentation."""
    lib = api_name.split(".")[0]
    parts = [f"为 {api_name} 生成可运行的API调用代码。请仅基于你对该API的了解。\n"]
    parts.append(f"## 输出\n1. {_import_stmt(lib)}\n2. 只输出可执行Python代码，不要解释\n3. 直接调用{api_name}，确保语法正确")
    return "\n".join(parts)


# ============================================================================
# Blinded classification prompt + annotation rubric
# ============================================================================

# The rubric below is the annotation instruction. It deliberately receives NO
# condition label (semantic/direct/zeroshot), so the annotator is blinded.
CLASSIFY_PROMPT = """你是一名代码审查专家。判断以下API测试代码的**失败原因**属于哪一类。

## 目标API
{api_name}

## 生成的代码
```python
{code}
```

## 执行错误
{error}

## 分类（单选，选最符合**根因**的那一类）
1. Version Drift（版本漂移）: 代码使用了在当前库版本中已被移除、重命名或路径变更的 API/参数/属性。
2. Invalid API Assumption（无效的API假设）: 代码假设了一个不存在的参数、返回类型或行为。
3. Semantic Mismatch（语义不匹配）: 代码逻辑与 API 应有的语义矛盾（参数类型错、功能理解错、调用方式错）。
4. Non-existent Constraint（不存在的约束）: 代码遵守了一个现实中不存在的约束/断言。
5. Improper Prompt（提示不合规）: 代码忽略了显式的生成要求（如未调用目标 API、使用了禁用构造、未按格式输出）。
6. Non-hallucination（非幻觉）: 失败源于环境/运行时问题（缺环境变量、超时、未初始化变量、数值错误等），而非 LLM 虚构。

## 若存在多个类别同时成立
按**失败因果链的最近根因**判定（即最先导致执行失败的那个原因）；仍无法判定时按如下优先级：
Version Drift > Invalid API Assumption > Semantic Mismatch > Non-existent Constraint > Improper Prompt > Non-hallucination。

## 输出（严格 JSON，不要 markdown 包裹）
{{"type": "1|2|3|4|5|6 之一", "reason": "简短理由", "confidence": "high|medium|low"}}"""


CLASSIFY_PROMPT_B = """你是独立的测试评审员。给定一个 API 测试程序及其运行结果，判定程序失败的最可能根因。

## API
{api_name}

## 代码
```python
{code}
```

## 报错
{error}

## 候选（单选根因）
1. Version Drift — 用了当前版本已删除/改名/迁移的接口。
2. Invalid API Assumption — 假设了不存在的参数/返回值/行为。
3. Semantic Mismatch — 与 API 语义矛盾。
4. Non-existent Constraint — 遵守了虚构的约束。
5. Improper Prompt — 违反生成指令。
6. Non-hallucination — 环境/运行时问题，非模型虚构。

多类并存时取失败链的最近根因；并列时按 1>2>3>4>5>6 排序。

输出 JSON：{{"type":"数字","reason":"理由","confidence":"high|medium|low"}}"""


# ----------------------------------------------------------------------------
# Annotation rubric (human-readable, to be reported in the paper / response)
# ----------------------------------------------------------------------------
ANNOTATION_RUBRIC = {
    "unit": "program-level",
    "scope": "Only programs whose execution fails (non-zero exit / timeout) are annotated. "
            "Programs that execute successfully are counted as non-hallucinating for the "
            "failure-attribution metric.",
    "categories": {
        "Version Drift": "The generated code references an API, parameter, or attribute that was "
                         "removed, renamed, or relocated in the installed library version.",
        "Invalid API Assumption": "The generated code assumes a parameter, return type, or runtime "
                                  "behavior that does not exist for the target API.",
        "Semantic Mismatch": "The generated code's logic contradicts the intended semantics of the "
                             "API (wrong argument types, misunderstood functionality, wrong call form).",
        "Non-existent Constraint": "The generated code obeys a constraint or assertion that is not "
                                   "present in the real API.",
        "Improper Prompt": "The generated code violates an explicit generation instruction (e.g., the "
                           "target API is never called, a forbidden construct is used, output format broken).",
        "Non-hallucination": "The failure is caused by environmental or runtime conditions (missing "
                             "environment variables, timeout, uninitialized variable, numeric error), "
                             "not by an LLM fabrication.",
    },
    "multi_category_rule": "When more than one category co-occurs, assign the category that is the "
                           "proximal cause of the execution failure (the first link in the failure "
                           "chain). If still tied, apply the deterministic priority: "
                           "Version Drift > Invalid API Assumption > Semantic Mismatch > "
                           "Non-existent Constraint > Improper Prompt > Non-hallucination.",
    "blinding": "Annotators see only (API name, generated code, execution error). The generation "
                "condition (semantic / direct / zero-shot) is never disclosed.",
    "agreement": "Two independent annotators label every failed program; agreement is reported as "
                 "Cohen's kappa (binary: hallucination vs. non-hallucination) and Fleiss' kappa "
                 "(six-category). Disagreements are resolved by the priority rule.",
}
