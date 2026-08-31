# RUN.md — 幻觉分布（分库逐项统计）

## 用途
统计语义单元 / 参数各字段的幻觉分布（`pt_analysis.json` / `tf_analysis.json` / `oneflow_test_analysis.json`），
`full_report.md` 汇总。

## 运行命令
```bash
export PYTHONPATH=evaluate:.
python3 run.py pt tf of pd     # 分库分析；无参数默认 pt tf
```

## 输出
`pt_analysis.json` / `tf_analysis.json` / `oneflow_test_analysis.json`（逐字段幻觉数/比例）、`full_report.md`。

## 复现对应
论文 RQ4 幻觉分布图（幻觉集中在 Definition/Constraint 字段；API 名幻觉的主要来源）。
