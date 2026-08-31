# SF/evaluate/unit — API 语义单元组合数量评估

对数据集上所有 API 的语义单元组合数量与有效性分布进行系统性评估。
以 PyTorch（PT）与 TensorFlow（TF）为代表，对每个 API 计算 **5 类语义单元** 的
**全组合空间** `C_full` 与 **语法错误剪枝后的有效空间** `U`。

## 方法

API 语义定义为一个五元组 `S = (S_d, S_c, S_p, S_f, S_e)`：

| 语义单元 | 符号 | 可分解性 | 取值空间 |
| --- | --- | --- | --- |
| Definition（定义） | `s_d` | 不可分解 | 1 个值 |
| Syntactic Constraint（语法约束） | `s_c` | 不可分解 | 0-1 个值 |
| Parameters（参数） | `s_p` | 可分解 | 每个参数**文档明确写出的取值**集合的笛卡尔积 |
| Functionality（功能） | `s_f` | 可分解 | 文档行为规则列表 |
| Example（示例） | `s_e` | 不可分解 | 文档代码示例列表 |

**严格口径**：参数取值空间由分解阶段（step3）按"**文档写什么就是什么**"枚举——文档只写类型名则不展开（`Number`→`["Number"]`、`Tensor`→`["Tensor"]`、`int`→`["int"]`、`bool`→`["bool"]`）；文档**明确列出子类型才展开**（"dtype 为 double 或 float"→`["Tensor:double","Tensor:float"]`）；文档写 optional/default None 则加 `"None"`。**绝不编造未提及的子类型**（不自动补 complex/bool/int32/int64）。

**Step 1 — 全组合生成**（[step4_recombine.py](step4_recombine.py)）：
```
C_full = V_d × V_c × V_p × V_f × V_e
|V_p|  = ∏_i |values(param_i)|   （values = 文档明确写出的取值）
```
空语义单元贡献 1 个"空"取值（不会把乘积归零）。

**Step 2 — 语法错误剪枝**（[step5_prune.py](step5_prune.py)）：
分解阶段 LLM 标注语义单元之间的兼容性约束，构成语法有效性谓词 `Φ(c)`：
- **`same_dtype`（参数类型绑定，最关键）**：文档写 "Must have the same type as X" 时，
  该参数与 X 绑定（如 raw_op 里 lr/l1/l2 都 "same type as grad"）。
- `incompatible_pairs`：互斥的参数取值组合（类型兼容性）
- `dependencies`："if X=v then Y∈{…}"（参数依赖）
- `value_ranges`：值域约束（记录性）

```
U = { c ∈ C_full | Φ(c) = true }
|U| = |V_d| · |V_c| · |V_f| · |V_e| · (# 满足 Φ 的参数赋值数)
```
关键：`same_dtype` 绑定组**折叠成一个维度**（取值空间取组内主维度的取值列表），
所以 bound 参数贡献 |shared| 而非各自取值数的乘积——例如 6 个 "same type as grad"
的参数（各 19 种 dtype）从 19⁶ 折叠为 19。**精确计数，不用 pairwise**。

## 目录结构

```
unit/
├── config.py          # 路径 / 端点 / 阈值
├── llm_util.py        # LLM 调用 + JSON 解析（复用 main.llm_client）
├── step1_help.py      # 帮助信息收集（PT 走 torch import，TF 直接用 seed）
├── step2_extract.py   # 5 类语义提取（复用 main.semantic_extractor）
├── step3_decompose.py # 文档取值空间枚举 + 兼容性约束标注（LLM）
├── step4_recombine.py # 全组合 + 基数
├── step5_prune.py     # 确定性剪枝 + 有效组合计数
├── analyze.py         # 分布聚合 → analysis.json
├── report.py          # 最终报告 → report.md
├── run.py             # 编排（可续跑）
└── output/            # 所有中间结果与最终报告
```

## 运行

```bash
cd /home/zhourongkui/work/2025/SF

# 采样验证（每库 30 个 API）
python -m evaluate.unit.run --all --limit 30

# 全量评估（1964 PT + 4403 TF，需要数小时 + LLM 调用）
python -m evaluate.unit.run --all

# 单库
python -m evaluate.unit.run --lib pytorch
python -m evaluate.unit.run --lib tensorflow

# 跳过 LLM，仅对已有提取/分解结果重算组合 + 报告
python -m evaluate.unit.run --skip-llm
```

每个阶段可续跑：已出现在对应输出文件中的 API 会被跳过。

## 中间结果（output/）

| 文件 | 阶段 | 内容 |
| --- | --- | --- |
| `{lib}_help.jsonl` | step1 | `{api_name, help_msg}` |
| `{lib}_extract.jsonl` | step2 | `{api_name, semantics}` |
| `{lib}_decompose.jsonl` | step3 | `{api_name, param, compatibility}` |
| `{lib}_combos.jsonl` | step4+5 | `{api_name, cardinalities, full_count, valid_count, validity_ratio, prune_reasons}` |
| `analysis.json` | analyze | 分布统计 |
| `report.md` | report | 最终报告 |
