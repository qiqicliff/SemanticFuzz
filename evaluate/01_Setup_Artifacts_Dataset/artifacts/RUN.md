# RUN.md — 发布样例包与语义模板（Artifacts）

## 用途
- `extract.py` — 从 `test_cases.json` 抽取/构建发布样例包（`args` 见脚本），产出 `test_cases_stats.json`
- `prompts_and_semantics_en.json` — 语义单元提示词与分解语义（审稿人可审计的提示内容）
- `semantic_templates_en.json` — 语义模板
- `API_pt/tf/oneflow/paddle*.txt`、`API_*_100.txt` — API 覆盖清单 + 随机 100 API 样本（seed 42）

## 运行命令
```bash
# 抽取样例统计（默认输入为上游 test_cases.json）
python extract.py
```

## 复现对应
论文 §Setup 627 测试样例发布包（note：正式统计基于 API 全集 6,395）与 RQ3/RQ4 随机 100 API 抽样。
