# RUN.md — SemanticFuzz 主框架（Framework Code）

## 用途
SemanticFuzz 的端到端主流水线：**step1 help 消息收集 → step2 语义划分 → step3 测试程序生成**，
对应论文方法部分（语义分解 + 重组后的测试生成）。

## 源码来源
- `main/`（PyTorch / TensorFlow 全量版，含 `semantic_extractor.py`、`step1_help_msg.py`、`step2_partition.py`、`step3_fuzz.py`、`pipeline.py`、`run.py`）
- `program_gen/`（OneFlow / PaddlePaddle 程序生成版，`run.py` 为入口）
- `evaluate/discussion/`（本目录 `run.py` 的对应上游）

## 运行命令

### PyTorch / TensorFlow（数据集主流水线，默认输出 `main/output/`）
```bash
# 冒烟测试：3 个 API 走完整三步
python run.py --max-apis 3

# 全量（PT 代码库 1,992 / TF 4,403 API）
python run.py --csv api_list/API.txt --max-apis 1992
python run.py --csv api_list/API_tf.txt --max-apis 4403

# 分步执行
python run.py --csv api_list/API_pt.txt --step1-only     # help 收集
python run.py --csv api_list/API_pt.txt --step2-only     # 语义划分
python run.py --csv api_list/API_pt.txt --step3-only     # 测试生成
```

### OneFlow / PaddlePaddle（程序生成版）
```bash
python run.py oneflow   # 默认 100 API
python run.py paddle --max-apis 1757
python run.py oneflow --verify   # 快速验证模式（3 API）
```

## 输入 / 输出
- 输入：`API_pt.txt / API_tf.txt / API_oneflow.txt / API_paddle.txt`（仅 API 名，见 `api_list/`）
- 输出：每库 `*_help.jsonl`、`partition_*.json(l)`、`test_code_<api>/`、`step3_status_*.json`
- 依赖：见 `requirements.txt`；LLM 配置见 `config.py` / `llm_client.py`（Qwen2.5-Coder-7B，temperature=0，seed=42）

## 复现对应
论文 §Method 语义分解/重组；RQ1 测试集（1,455/2,340）与 RQ3 语义单元的数据来源。
