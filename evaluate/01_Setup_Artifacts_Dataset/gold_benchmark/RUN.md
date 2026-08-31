# RUN.md — 语义分解/重组/边界人工评估金标准（Gold Benchmark）

## 用途
40-API 基准（PT/TF/OF/PD 各 10）上的三项人工标注评估：
- **E1 值空间枚举**（金标准 155 值单元，F1 0.928）
- **E2 重组有效性**（抽样 100，58%）
- **E3 边界推断**（金标准 59 边界，F1 0.857）

数据：`*_gt_results_en.json`（PT/TF/OF/PD 各库 GT 结果）。
代码：`gold_extractor.py`（确定性金标准抽取）、`run_evaluation.py`（跑 LLM + 算指标）。

## 依赖（相对包结构，本目录内已镜像）
- `evaluate/unit/`（`step3_decompose`）
- `main/`（`llm_client`、`semantic_extractor`）

## 运行命令
```bash
PYTHONPATH=. python run_evaluation.py        # 40 API 分解 + E1/E3 指标
PYTHONPATH=evaluate/unit:main:. python run_evaluation.py
```

## 输出
每库 `*_gt_results_en.json`；指标见论文附录 Detailed Evaluation（E1 0.925/0.931/0.928；E2 58%；E3 0.750/1.000/0.857）。
