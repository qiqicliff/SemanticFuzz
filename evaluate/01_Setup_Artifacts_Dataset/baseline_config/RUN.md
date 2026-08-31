# RUN.md — 基线配置与对比说明（Baseline Config）

## 用途
`baseline_config.md` / `baseline_config_en.md` 给出与 FreeFuzz / DeepREL / TitanFuzz / DFuzz 对比实验的
**统一配置**：硬件（AMD EPYC 7282 + 单卡 A800 50GB）、框架版本（PT 2.4.1 / TF 2.17.0）、
随机种子 42、温度 0、单 API 预算 600 s、各库最长运行 PT 8h / TF 12.5h / OF 12.5h / PD 12.5h。

## 运行说明
- 基线全部复用各工具官方默认配置（无参数微调）：
  - FreeFuzz：`https://github.com/ise-uiuc/FreeFuzz.git`（官方默认 config.ini）→ `torch-output/`、`tf-output/`
  - DeepREL：`https://github.com/ise-uiuc/DeepREL.git`（官方 `[DeepREL]` 配置）
  - TitanFuzz：`https://github.com/ise-uiuc/TitanFuzz.git`，默认模型 `facebook/incoder-6B`（InCoder-6B）
  - DFuzz：官方开源版（edge_case_extraction / get_api_reference / gen_program 三段流程）
- 各基线在**同一 API 集合**（`API_pt.txt` 1,992 / `API_tf.txt` 4,403）上运行，口径与 SemanticFuzz 完全一致。

## 输出
各基线测试用例、崩溃/超时/异常日志（分类记录），用于 RQ1 覆盖率与 RQ2 缺陷对比。
