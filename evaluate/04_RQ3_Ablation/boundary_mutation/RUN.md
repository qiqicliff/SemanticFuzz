# RUN.md — 语义单元边界变异 / 来源消融（RQ3.7）

> 复现明细见同目录 `15_historical_bugs_repro.md`；历史语料与完整消融见
> `historical_corpus_and_ablation.md`。

## 用途
验证语义单元触发的**边界值**（zero / negative / huge / out-of-range / dtype / cross-shape / rank）能复现历史 bug，
并按来源（document / historical / LLM）统计覆盖（0/15、13/15、15/15）。

## 运行命令（无参数，直接执行）
```bash
export PYTHONPATH=. ; export API_KEY=... OPENAI_BASE_URL=...

# 1) 15-bug 边界来源消融（历史匹配 + LLM 靠近，含 SEM）
python3 ablation_experiment.py        # -> ablation_experiment.json|_summary.json
python3 ablation_full_experiment.py  # 完整流程（历史匹配固定规则 + LLM 温度!=0 重复 N 次）
python3 ablation_llm_rule.py      # LLM 规则枚举逐参数 -> ablation_llm_rule.json
python3 ablation_semantic.py        # 语义类比阈值 -> ablation_semantic.json
python3 ablation_final_report.py    # 汇总 -> ablation_real_result.json / ablation_report.md

# 2) 历史语料边界提取（接受/拒绝计数）
python3 crawl_historical_bugs.py   # 爬取 643 条 dated+versioned 历史 bug -> historical_bug_corpus.jsonl
python3 extract_boundaries.py       # 模式提取 -> boundary_extraction_summary.json
python3 boundary_acceptance.py     # A1 特异性 / A2 可执行性 / A3 去重

# 3) bug 清单辅助
python3 analyze_bugs.py
```

## 输出
`ablation_*` 系列 json / `_summary.json`、`ablation_report.md`、`historical_bug_corpus.jsonl`。

## 复现对应
论文 RQ3.7 边界变异表格（doc=0、hist=13≈87%、LLM=15=100%，LLM > 历史 > 文档）。
