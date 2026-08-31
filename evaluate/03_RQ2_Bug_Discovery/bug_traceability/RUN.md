# RUN.md — Bug 可追溯性账目

## 用途
75 个 bug 的逐条追溯明细：Issue 链接 / 影响版本（PT 2.6.0、TF 2.17.0）/ 触发描述 /
最小复现代码，输出 `per_bug_traceability.csv|json|xlsx`。是 15 个代表 bug 复现明细
（../boundary_mutation/15_historical_bugs_repro.md）的数据源。

## 运行命令
```bash
python3 bug_accounting.py --all
python3 analyze_bugs.py --export-xlsx --traceability
```

## 输出
`per_bug_traceability.csv` / `.json` / `.xlsx`（75 行：Issue / API / 影响版本 / 边界类型 / 最小复现）。

## 复现对应
论文 RQ2 影响版本口径（PT 2.6.0、TF 2.17.0）；RQ3.7 边界来源消融的 15 个代表 bug。
