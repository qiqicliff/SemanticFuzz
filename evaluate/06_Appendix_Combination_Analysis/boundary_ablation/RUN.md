# RUN.md — 边界来源消融数据分析（附录）

## 用途
从 643 个历史 bug 语料学到的边界对 15 个代表 bug 的覆盖消融，输出
`ablation_boundary_source.json|_summary.json`、`boundary_extraction_summary.json`、
`boundary_acceptance.json`；`semantic_unit_interaction.py` 分析语义单元组合交互。

## 运行命令（无参数，直接执行）
```bash
export PYTHONPATH=.
python3 crawl_historical_bugs.py     # 643 条历史 bug（created_at < 2024-06-01）
python3 extract_boundaries.py        # -> boundary_extraction_summary.json（接受 10 类 / 拒绝 1369+45）
python3 boundary_acceptance.py     # -> boundary_acceptance.json
python3 ablation_boundary_source.py # 15 bug × 三来源 -> ablation_boundary_source.json|_summary.json
python3 semantic_unit_interaction.py
python3 bug_accounting.py --all   # 用量（源头 75 bug 账目）
```

## 输出
`ablation_boundary_source.json`（每 bug：document/historical/llm 覆盖）、`*_summary.json`。

## 复现对应
RQ3.7 边界来源消融（0/15、13/15、15/15）；与 ../boundary_mutation 及 04_RQ3_Ablation/boundary_mutation 一致。
