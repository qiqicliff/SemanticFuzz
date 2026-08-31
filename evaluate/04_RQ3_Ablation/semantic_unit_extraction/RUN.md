# RUN.md — 语义单元抽取质量（E1）

## 用途
验证语义单元抽取（help → Definition/Constraint/Parameters/Functionality/Example）的质量：
`analysis.json`（每单元抽取正确率/召回）、`report.md`。代码：`evaluate/unit/`（step1 抽取 → step2 约束 → step3 参数 → step4 功能/示例 → step5 剪枝）。

## 运行命令
```bash
export PYTHONPATH=evaluate/unit:.
python3 -m evaluate.unit.run --lib pytorch --limit 30   # 冒烟
python3 -m evaluate.unit.run --all                       # 全量（PT/TF 全 API）
python3 -m evaluate.unit.report                         # 生成 analysis.json / report.md
```

## 输入/输出
- 输入：四库 API 清单（`API_*.txt` 与 40-benchmark 子集 `API_*_40benchmark.txt`）
- 输出：`analysis.json`、`report.md`

## 复现对应
论文 E1：155 语义单元、38→44 约束、23→40 种子参数；两位博士生交叉验证（Fleiss' κ=0.89）。
