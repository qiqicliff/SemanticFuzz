# RUN.md — API 种子与 help 消息收集（API Seeds）

## 用途
从各 DL 框架实际解释器收集 API 种子与 `help()` 文档消息，产出后续语义划分/生成的输入。

- `pytorch_api_seed.jsonl` — PyTorch API 种子（语义提取输入）
- `oneflow_api_list_html.csv` / `paddle_apis.txt` — OneFlow / PaddlePaddle API 清单
- `step1_help_msg.py` — help 消息收集脚本（源码来自 `program_gen/step1_help_msg.py`、`main/step1_help_msg.py`）

## 运行命令
```bash
# 从解释器获取 API help 消息（冒烟）
python step1_help_msg.py --api pytorch --limit 3
python step1_help_msg.py --api tensorflow --limit 3
python step1_help_msg.py oneflow --verify

# 全量 help 收集（按库）
python step1_help_msg.py pytorch --all        # 全 API 生成 help
python step1_help_msg.py tensorflow --all
python step1_help_msg.py oneflow --all
python step1_help_msg.py paddle --all
```
（不同库参数化见对应的 `main/` / `program_gen/` 上游版本。）

## 输入 / 输出
- 输出：`{lib}_api_seed.jsonl`、`{lib}_help.jsonl`（供 framework_code step1 复用或直接写入 `main/output/`）
- 依赖：各框架已安装；PT **2.4.1**、TF **2.17.0**、OF **0.9**、PD **3.0**

## 复现对应
论文 §Setup/Dataset（API 全集 PT 1,992 / TF 4,403 / OF 904 / PD 1,757）。
