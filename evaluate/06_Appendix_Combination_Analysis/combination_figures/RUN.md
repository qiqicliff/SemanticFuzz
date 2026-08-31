# RUN.md — 组合分析图

## 用途
生成附录组合分析 5 张图：
- fig1 组合数分布箱线（每 API 有效种子数，含 single 变体）
- fig2 组合数直方图
- fig3 组合维度（原子参数数）统计
- fig4 语法剪枝比例
- fig5 Top-K 组合覆盖率

## 运行命令
```bash
python3 plot_figures.py     # 重新生成 5 张图（依赖 ../combination_counts/*_combos.jsonl）
# 或单图：
python3 fig.py
```

## 输出
`fig1_combination_boxplot.{pdf,png}`、`fig1_combination_boxplot_single.{pdf,png}`、`fig2_histogram.*`、`fig3_dimensions.*`、`fig4_pruning.*`、`fig5_topk.*`（dpi 300）。

## 复现对应
论文附录组合分析各图；数据源 ../combination_counts。
