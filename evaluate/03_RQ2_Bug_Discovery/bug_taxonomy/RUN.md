# RUN.md — 缺陷分类（taxonomy）

## 用途
对 75 个 bug 做缺陷类别归并（分段错误、缓冲区溢出、数值不一致……），输出
`bug_taxonomy.json`、`bug_accounting.json` 与人类可读汇总 `bug_accounting_summary.txt`。

## 运行命令
```bash
python3 bug_accounting.py --all    # 状态核算
python3 analyze_bugs.py           # 分类统计
```

## 输出
`bug_taxonomy.json`（类别分布）、`bug_accounting.json`（分库×状态矩阵）、`bug_accounting_summary.txt`。

## 复现对应
论文 RQ2 Table tab-taxonomy；类别口径与 15 个代表 bug 明细（../boundary_mutation 目录）一致。
