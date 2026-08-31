# RUN.md — 幻觉对照实验（RQ4，全 library 四-Target 消融）

## 用途
对比四种 prompt 策略的 API 幻觉率（target 无出口时 LLM 仍虚构该类）：
**semantic**（本方法，5 单元语义增强）vs **direct**（整段 help 直问）vs **zero-shot**（无参考）。
生成→分类两阶段：`preprocess.py` 采样 → `generate.py` LLM 生成（Qwen2.5-Coder-7B, temp 0.0）→
`classify.py` 分类。

## 运行命令
```bash
export PYTHONPATH=evaluate/unit:main:evaluate:.
# 冒烟（每库 5 API 快速自检）：
python3 run_all.py --libs pt tf --smoke 5
# 全量四库：
python3 run_all.py --libs pt tf of pd
# 手动分步：
python3 preprocess.py --libs pt tf            # 采样 target/种子 API
python3 generate.py   --libs pt tf          # API_KEY/OPENAI_BASE_URL 环境变量
python3 classify.py   --libs pt tf          # 幻觉分类
python3 stats.py                          # 汇总 -> controlled_results.json
```

## 输出
`controlled_results.json`（semantic/direct/zero-shot 幻觉率与置信区间）、`results/`、`data/`。

## 复现对应
论文 RQ4：pooled hallucination 3.4%±0.28%（semantic）vs 4.4%±0.27%（direct）vs 5.5%±0.63%（zero-shot）；bootstrap 差异 [−1.27,−0.90]。
