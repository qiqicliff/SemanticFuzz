# RUN.md — 分解→重组（E2：40-API benchmark 语义保真）

## 用途
验证"API 文档分解为 5 语义单元（Definition/Constraint/Parameters/Functionality/Example）→ 重组 U"后，
与原始 API 的语义一致性。40 API（PT 25 + TF 15）分 4 档（E1 抽出单元数 / E2 单元相似度 / E3
约束保真）。`gold_extractor.py` 从文档原文**确定性抽取**金标准（不依赖 LLM），两博士生交叉标注 κ=0.89。

## 运行命令
```bash
export PYTHONPATH=evaluate/unit:main:.
# 金标准抽取（确定性，从 bench_40.json 的 help 文本）
python3 gold_extractor.py            # -> gold/gold_value_space.json / gold/gold_boundary.json
# 主评估：LLM 分解 40 API + 算 E1/E2/E3 指标
python3 run_evaluation.py          # -> results.json
# 4 档 / 全量 1000 采样 / 独立采样变体
python3 run_e2_all4.py
python3 run_e2_full.py          # 全量组合
python3 run_e2_sampling.py      # 采样 1000
```

## 输出
`bench_40.json`（输入）、`predicted.json`（LLM 分解）、`gold/*.json`、`results.json`（E1 155 单元 F1 0.928、E2 58%、E3 59 边界 F1 0.857）、`e2_all4_result.json`、`e2_full_sampled_1000.json`。

## 复现对应
论文 E2 语义保真表（Definition/Constraint 保真 / Parameters / Functionality 相似度），40-API benchmark。
