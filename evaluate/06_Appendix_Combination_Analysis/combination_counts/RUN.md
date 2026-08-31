# RUN.md — 组合计数与笛卡尔空间（C_full → U 剪枝）

## 用途
统计逐 API 的原子参数数 → 组合数分布（`count.txt`），以及剪枝前后空间规模；`pt_combos.jsonl` /
`tf_combos.jsonl` 为逐 API 种子组合样本。`analyze.py` 汇总。

## 运行命令
```bash
export PYTHONPATH=.
# 冒烟：
python3 -m 06_Appendix_Combination_Analysis.combination_counts.run --lib pytorch --limit 30
# 全量：
python3 -m 06_Appendix_Combination_Analysis.combination_counts.run --all
python3 -m 06_Appendix_Combination_Analysis.combination_counts.analyze   # -> count.txt
```

## 输出
`pt_combos.jsonl` / `tf_combos.jsonl`、`count.txt`（组合数分布：PT/TF 组合规模与剪枝后有效组合）。

## 复现对应
论文附录组合分析（C_full 组合数分布、语法剪枝比例的图：本目录组合分析图见 ../combination_figures）。
