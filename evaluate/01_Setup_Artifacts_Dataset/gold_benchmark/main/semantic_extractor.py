"""
Semantic Extractor — 5-category API semantic analysis (v2).

Unified JSON template (same as GT for direct comparison):

  Non-partitionable (verbatim from doc):
    1. Definition         — API 定义（文档原文）
    2. Syntax Constraint  — 跨参数约束（文档原文）
    5. Example            — 代码示例（文档原文，不可划分）

  Partitionable (decompose what doc says, not enumerate):
    3. Param              — 参数类型标注（文档写什么类型就记什么）
    4. Functionality      — 文档明确描述的行为规则（不推断测试场景）

Key principles (v2):
  - No enumeration: param.values = [documented type], not guessed subtypes
  - No inference: functionality = documented behavioral rules only
  - Verbatim: definition, constraint, example all use document original text
"""

SEMANTIC_EXTRACTION_SYSTEM = """你是一个精确的API文档结构提取器。你的任务是将API文档的内容填入固定的JSON模板。

核心原则：
1. 只填文档中明确写的内容，不做推理和枚举
2. 所有文本字段使用文档原文，不要改写
3. 文档没有的内容就留空
4. param.values 只填文档中标注的参数类型名，不要枚举具体取值
5. functionality 只填文档明确描述的行为规则，不要推断测试场景
6. example 只填文档中的代码原文，不要自己写"""

SEMANTIC_EXTRACTION_PROMPT = """请将以下API文档的内容填入固定的JSON模板。严格使用文档原文。

## API文档
{help_msg}

---

## 一、不可划分语义（文档原文直接填入，不参与组合）

### 1. definition（字符串）
- 填入API的核心功能说明，使用文档原文
- 可以包含完整的功能描述段落
- 如果没有明确说明，填 "文档未明确说明"

### 2. syntax_constraint（字符串）

填入文档中的**硬性约束**（违反后必然出错，不是参数说明或功能描述）。

**以下属于硬性约束（要提取）：**
- 互斥规则："X and Y are mutually exclusive"
- 异常条件："Throws RuntimeError if X"
- 使用限制："Works only for CPU tensors"、"Only available in dygraph mode"
- 必须满足的前提条件（非参数默认值）："input must be a 2D tensor"
- Note/Warning 中的约束性内容

**以下不属于硬性约束（不要提取）：**
- ❌ 参数取值范围描述 → 属于 param
- ❌ 参数默认行为：如 "Default: if None, uses current device" → 属于 param
- ❌ "If keepdim is True, then..." → 属于 functionality 或 param
- ❌ 一般功能描述 → 属于 definition

**特别注意**：参数之间的互斥/不兼容规则（如"strides>1 is incompatible with dilation_rate>1"、"X and Y are mutually exclusive"）属于硬性约束，必须提取。

如果文档没有硬性约束，填空字符串 ""

如果文档没有硬性约束，填空字符串 ""

### 3. example（数组，不可划分）
- 提取文档中的**所有**可执行 Python 代码示例
- **逐个检查**文档中每个包含 `>>> ` 提示符的代码块，确保不遗漏任何一个
- 如果一个 API 文档中有多个示例，**必须全部提取**
- code: 代码原文（完整复制，包括 >>> 提示符）
- source: "文档原文"
- 如果文档没有示例，输出空数组 []
- **不要自己推断或编写示例代码**

**判断什么是真正的代码示例（满足以下任一即可）：**
- ✅ 包含 `>>> ` 交互式提示符的 Python 代码
- ✅ 包含 `import`、`from`、`def`、`class` 等 Python 关键字的代码块
- ✅ 包含实际 API 调用（如 `flow.xxx()`、`torch.xxx()`、`paddle.xxx()`、`tf.xxx()`）

**以下不是代码示例，不要提取：**
- ❌ 张量形状伪代码：`operator.shape = [B1,...,Bb] + [M, N]`
- ❌ 数学公式/记号：`Out = alpha * x * y + beta * input`
- ❌ 参数说明中的类型标注：`x (Tensor): input tensor`
- ❌ 纯文本描述中出现的代码片段引用（如 `isinstance(obj, Tensor)`）

---

## 二、可划分语义（按文档内容分解，不枚举不推断）

### 4. param（对象）

对文档列出的每个参数，记录文档中标注的类型。

**核心规则（非常重要）：**
- values 字段填文档中标注的**参数类型名**，作为单元素数组
- 文档写 `dtype (oneflow.dtype, optional)` → values: ["oneflow.dtype"]
- 文档写 `requires_grad (bool, optional)` → values: ["bool"]
- 文档写 `data (array_like)` → values: ["array_like"]
- 文档写 `input (Tensor)` → values: ["Tensor"]
- **绝对不要**从类型名展开枚举（如不要从 oneflow.dtype 拆成 float32/int64）
- **绝对不要**猜测参数可能取什么值
- 如果文档没有标注类型，填 ["未标注类型"]
- 在 description 中记录文档对该参数的说明（原文）
- 在 source 中记录参数定义的文档原文片段

示例：
文档: `dtype (oneflow.dtype, optional): the desired data type. Default: if None, infers from data.`
→ {{"description": "the desired data type. Default: if None, infers from data.", "values": ["oneflow.dtype"], "source": "dtype (oneflow.dtype, optional): the desired data type. Default: if None, infers from data."}}

文档: `requires_grad (bool, optional): If autograd should record operations. Default: False`
→ {{"description": "If autograd should record operations. Default: False", "values": ["bool"], "source": "requires_grad (bool, optional): If autograd should record operations. Default: False"}}

### 5. functionality（数组）

将文档中**对API核心行为**的描述逐条提取。只要文档说了API会做什么、返回什么、等价于什么、有什么限制，都应该提取。

**核心规则：**
- 文档中描述API行为的一句话 → 一个 functionality 条目
- scenario: 行为的简短中文概括
- variations: 文档原文中描述该行为的具体语句（作为单元素数组）
- rationale: "文档明确描述的行为"

**以下4类都属于"行为描述"，全部要提取：**

1. **功能描述类**（最常见，**必须优先提取**）：
   - **特别注意文档开头**：函数签名下的第一句描述（如"Returns..."、"Computes..."、"Creates..."）通常是最核心的功能行为，绝对不能遗漏
   - "Returns a tensor filled with zeros" → 提取
   - "Constructs a tensor with data" → 提取
   - "Computes the sum of input" → 提取
   - "Sets options for printing" → 提取
   - 示例：`{{"scenario": "返回与输入相同形状的全零张量", "variations": ["Returns a tensor filled with scalar value 0, with the same size as input"], "rationale": "文档明确描述的行为"}}`

2. **等价/别名类**：
   - "X is equivalent to Y" → 提取
   - "Same as Z" → 提取
   - "Analogous to numpy.xxx" → 提取
   - 示例：`{{"scenario": "等价于zeros(input.shape, dtype=input.dtype)", "variations": ["zeros_like is equivalent to zeros(input.shape, dtype=input.dtype)"], "rationale": "文档明确描述的行为"}}`

3. **约束/异常类**：
   - "Throws RuntimeError if X" → 提取
   - "X and Y are mutually exclusive" → 提取
   - "Works only for CPU tensors" → 提取

4. **行为保证/副作用类**：
   - "The returned tensor and ndarray share the same memory" → 提取
   - "Modifications to the tensor will be reflected in the ndarray and vice versa" → 提取
   - "This function is simply doing isinstance(obj, Tensor)" → 提取

**以下内容绝对不要放入 functionality：**
- ❌ 参数默认值描述："Default: if None, uses the current device" → 属于 param.description
- ❌ 参数默认值描述："Default: if None, the returned tensor is local one" → 属于 param.description
- ❌ 参数默认值描述："Default: False"、"Default: 0"、"Default: 10.0" → 属于 param.description
- ❌ 参数默认值描述："If not specified, defaults to..." → 属于 param.description
- ❌ 代码示例（属于 example）
- ❌ 推测的测试场景
- ❌ 纯格式/排版说明

**判断标准：如果一条描述的主语是某个参数（如 device、dtype、placement、sbp），且描述的是该参数未传入时的默认行为，那么它属于 param.description，不属于 functionality。**

**如果没有行为描述，输出空数组 []**

---

## 最终输出

严格输出JSON（不要markdown代码块包裹）：
{{
  "definition": "API功能定义原文",
  "syntax_constraint": "约束条件原文（多条换行分隔），无则空",
  "param": {{
    "参数名": {{
      "description": "参数说明原文",
      "values": ["文档标注的参数类型"],
      "source": "参数定义的文档原文片段"
    }}
  }},
  "functionality": [
    {{
      "scenario": "行为规则的简短描述",
      "variations": ["规则的具体内容"],
      "rationale": "文档明确描述的行为规则"
    }}
  ],
  "example": [
    {{
      "code": "代码原文",
      "source": "文档原文"
    }}
  ]
}}"""
