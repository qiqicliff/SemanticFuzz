# re_imp_bond — 多维语义分解/重组/边界评估基准（回应审稿人）

针对审稿意见"仅评估了语义提取的 P/R/F1，未直接评估分解器的值空间枚举、重组组合的有效性、以及推断的语义边界是否准确"，我们在原有 40-API 语义提取基准（PyTorch / TensorFlow / OneFlow / PaddlePaddle 各 10 个）基础上，扩展为三项独立评估任务，每项 40 条评估样本（每库 10 条）。

## 三项任务

| 任务 | 评估对象 | 指标 |
| --- | --- | --- |
| **E1 分解器值空间枚举** | 分解器是否正确枚举参数取值空间与功能取值空间 | 精确率 / 召回率 / F1 |
| **E2 重组组合有效性** | 重组后的语义组合是否语法有效（类型兼容） | 有效性比率 |
| **E3 语义边界推断** | 推断的类型绑定/互斥/值域边界是否准确且相关 | 精确率 / 召回率 / F1 |

## 匹配规则（明确定义，回应审稿人"缺失匹配准则"）

- **取值归一化**：小写、去库前缀（`tf./torch./oneflow./paddle.`）、`tuple of ints`→`tuple`、`Tensor:float32`→`float32`（子类型）。
- **值空间匹配**：归一化后的集合交集；P/R/F1 按 tp/fp/fn 逐参数聚合，宏平均到库。
- **功能场景匹配**：`scenario` 字符串精确匹配（strip 后）。
- **边界匹配**：`same_dtype` 组展平为无序参数对后做集合匹配；互斥/值域按参数名匹配。
- **组合有效性判定**：一个组合有效当且仅当每个 gold `same_dtype` 组内所有参数共享同一子类型（子类型 = `:` 后部分，无 `:` 则取整串）。

## 金标准构建协议（gold_extractor.py）

金标准**只从文档原文确定性抽取**，不依赖 LLM（避免循环）：

- **值空间**：参数优先取文档 dtype 列表（`Must be one of the following types: ...` 或 `from: ...`）；其次取文档枚举（`One of "x", "y" ...`）；否则取 GT 类型名（按 `or`/`|`/`,` 切分），"未标注类型"则从描述关键词（tensor/tuple/single number/string/bool/dtype）推断。
- **边界**：`same_dtype` 来自 `Must have the same type as X`（限定双方均为真实参数名）；`exclusive` 来自 `mutually exclusive`；`value_range` 来自 `in [-N, N)` / `must be in`。

注：确定性抽取是金标准的**初版**，论文中由两位博士生独立标注并交叉验证（Fleiss' κ=0.89），可在此文件上精修。

## 文件

```
data/bench_40.json          # 40 API 的 help + GT 语义（输入）
data/predicted.json         # LLM 分解器输出（40 API）
data/results.json           # 三项任务指标
gold/gold_value_space.json  # E1 金标准（参数值空间 + 功能场景）
gold/gold_boundary.json     # E3 金标准（类型绑定/互斥/值域）
gold_extractor.py           # 确定性金标准抽取器
run_evaluation.py           # 实验主程序（跑 LLM + 算三项指标）
```

## 运行

```bash
cd /home/zhourongkui/work/2025/SF
python3 evaluate/re_imp_bond/run_evaluation.py   # 跑 40 API 的 LLM 分解 + 算指标
```
