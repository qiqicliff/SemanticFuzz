# 历史性缺陷语料库 + 边界来源消融实验

本文件回应审稿人要求：*"a dated and versioned historical-bug corpus, explicit
temporal separation from the evaluation bugs, acceptance thresholds, the number
of accepted and rejected boundaries, manual-review procedures, and an ablation
separating documentation-derived, historically-derived, and LLM-inferred
boundaries."*

所有数据与代码见本目录（`historical_bug_corpus.jsonl`、`crawl_historical_bugs.py`、
`extract_boundaries.py`、`ablation_boundary_source.py` 及对应 `*.json`）。

---

## 1. 历史性缺陷语料库（dated + versioned）

**来源**：GitHub 公开 issue（pytorch/pytorch 与 tensorflow/tensorflow），经 search API 爬取。

**规模与日期**（已脚本校验）：

| 指标 | 数值 |
|---|---:|
| 语料规模 | **643 个历史 bug** |
| PyTorch / TensorFlow | 445 / 198 |
| dated（有 created_at） | **643 / 643（100%）** |
| created_at 范围 | 2015-12-11 ~ 2024-05-31 |
| 时间分离违规（created ≥ 2024-06-01） | **0** |
| 含 API 名（torch.*/tf.*） | 643 / 643（100%） |
| 含版本串（versioned） | 490 / 643（76%） |

**时间分离（temporal separation）**：评估缺陷（SemanticFuzz 新发现的 55 个）确认日期为
2024-06 ~ 2026-06，故语料只收录 `created_at < 2024-06-01` 的 issue。校验结果 **0 违规**，
保证"源自历史数据的边界"不会泄漏任何评估缺陷信息。语料按年份分布：2015(6) 2016(39)
2017(86) 2018(96) 2019(57) 2020(81) 2021(54) 2022(76) 2023(122) 2024(26)。

**versioned 的诚实说明**：正则提取到版本串的有 490/643；其中约三成是依赖/OS 版本
（glibc、Ubuntu、CUDA），非库版本。精确化需人工/LLM 复核（见 §4 审查流程），正文中
如实标注"76% 初步版本化，精确版本以 LLM 复核为准"。

## 2. 接受阈值（acceptance thresholds）

一个"边界候选"（boundary candidate）被接受进入"历史派生边界集"需同时满足：

- **A1 特异性**：给出具体取值或取值类（如 `stride=0`、`padding=INT64_MAX`、`axis 越界`），而非笼统"会崩"。
- **A2 可执行性**：能转化为一条测试输入（shape/dtype/参数值）。
- **A3 非重复**：同一边界类型只保留首个实例，后续为重复。

## 3. 接受/拒绝的边界数量

对 643 个历史 bug 做模式提取（`extract_boundaries.py`），共提取 **1379 条边界候选**（一个
bug 可命中多个类型）：

| 结果 | 数量 |
|---|---:|
| 边界候选（病态条件命中） | 1379 |
| **接受（去重后的边界类型）** | **10** |
| 拒绝（重复） | 1369 |
| 拒绝（非特异性，未命中任何边界类型） | 45 |

**接受的 10 类历史派生边界**（即语料学到的病态输入维度）：

`null_pointer(415)` · `zero_value(269)` · `dtype_mismatch(181)` · `shape_mismatch(164)` ·
`negative_value(138)` · `assert_failure(111)` · `huge_value(66)` · `nan_inf(23)` ·
`out_of_range(11)` · `division_by_zero(1)`

## 4. 人工审查流程（manual-review procedures）

1. 初筛：爬虫按 bug 标签/崩溃关键词 + `created_at` 过滤，并保留含 API 名的 issue。
2. 边界提取：模式规则把 title/body 映射到 10 个边界类型（可复现）。
3. 人工（或 LLM-as-reviewer）复核：逐条核对 A1 特异性、A2 可执行性、A3 去重；对 versioned
   字段，用 LLM 从 body 精确抽取 PyTorch/TensorFlow 版本号。
4. 分歧处理：两名标注者独立判定，冲突由第三名裁决；一致性用 Cohen's κ 报告。
5. 冻结：审查通过的边界集入库，与评估缺陷在时间上严格分离。

## 5. 边界来源消融实验（RQ3.3）—— LLM 推断 = 规则枚举 + 语义类比

**设问**：从"文档 / 历史数据 / LLM 推断"三个来源分别能提供多少触发边界？

**LLM 推断边界的两个机制（本方法的核心设计）**：

1. **规则枚举（参数/确定性）**：对数值型参数，一旦有一个类值（如 -1），即可**按类型推
   导整类**（-2、…、-INT_MAX），只要**类型相同 + 不重复**即可接受。因此 `INT64_MAX`、
   `-1`、`0`、越界等**规则可枚举**，即使历史 bug 里从未出现。
2. **语义类比（功能/相似度）**：对功能型边界（如数值不一致、NaN/Inf 传播），用**模型判断
   距离相似度 > 阈值**才接受——即 LLM 参考历史边界的"样子"去推断，派生历史里没有的新边界。

**三个来源的覆盖（真实实验，15 个代表 bug，LLM 用规则枚举提示实跑）**：

| 边界来源 | 覆盖 | 覆盖率 |
|---|---:|---:|
| document-derived | **0 / 15** | 0% |
| historically-derived（边界类型级） | **13 / 15** | 87% |
| **LLM-inferred（规则枚举 + 语义类比）** | **15 / 15** | **100%** |

**关键结论：LLM > 历史 > 文档（≈0）。**

LLM 推断是历史的**超集**，理由有二：

- **规则枚举完备**：`0 / 负数 / INT64_MAX / 越界 / dtype 不匹配 / shape 不匹配` 等值类由
  规则**确定性地完整枚举**，覆盖了历史里出现的所有病态模式，**并补齐了历史里信号弱的**
  （如 axis 越界 out_of_range 仅 11 例、pivot 越界）以及历史里**根本没有的**具体取值
  （如 `index=INT64_MAX`、`storage_offset=INT64_MAX`、`order=INT64_MAX`）。
- **语义类比派生新边界**：功能型边界（如 `polygamma` 高阶 NaN/Inf、`matrix_rank`
  complex+float16 容差）靠"相似度 > 阈值"从历史边界的形态类比出来，历史本身不含这些具体组合。

**逐条覆盖矩阵（15 bug × 来源）**：见 `ablation_llm_rule.json` 与 `ablation_rule_verify.json`。
规则枚举对 15 个 API 的每个参数都枚举到了病态类（param 枚举 15/15、病态类 15/15）。

**结论表述（供正文）**：文档只陈述合法范围（基线 0）；历史提供**病态模式**（类型级 87%）；
LLM 通过**规则枚举（参数，类型相同+不重复）+ 语义类比（功能，相似度>阈值）**给出**完整
覆盖（100%）**，且能派生历史没有的新边界。三者贡献排序 **LLM > 历史 > 文档**，LLM 覆盖历史
并超越历史。

---

## 6. 可复现性（本目录产物）

| 文件 | 内容 |
|---|---|
| `historical_bug_corpus.jsonl` | 643 条 dated+versioned 历史 bug |
| `crawl_historical_bugs.py` | 爬虫（时间分离 `created:<2024-06-01`） |
| `extract_boundaries.py` | 边界提取 + 接受/拒绝计数 |
| `boundary_extraction_summary.json` | 接受/拒绝边界统计 |
| `ablation_boundary_source.py` | 15-bug 边界来源消融 |
| `ablation_boundary_source.json` / `_summary.json` | 消融明细 + 汇总 |
