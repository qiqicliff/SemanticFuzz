# 边界来源消融实验报告（RQ3.3）— 参数值边界 vs 语义功能边界

**对象**：15 个代表评估 bug（8 个参数值边界 + 7 个语义功能边界）。
**边界来源**：文档（基线）/ 历史语料（643 个 dated+versioned bug）/ LLM（规则枚举 + 语义类比）。
**方法**：历史匹配确定性（SEM=0）；LLM 温度 0.7、重复 5 轮，触发率有方差（SEM≠0）。

---

## 1. 两种边界类型（核心区分）

| 类型 | 定义 | 历史 | LLM |
|---|---|---|---|
| **参数值边界** | 参数取病态值：stride=0、padding=INT64_MAX、axis 越界、eps=-1、k=-1、dtype/shape 不匹配 | **可直接匹配**（同参数+同值类） | 规则枚举也能覆盖 |
| **语义功能边界** | 功能状态 × 参数值的**组合**：量化+stride、int64×CUDA、backward+zero-channel、complex+容差、设备错配 | 只有**相似分量**、**无组合** | **类比推断出组合** |

## 2. 15 个 bug 及边界值

**8 个参数值边界（历史直接命中，SEM=0）：**

| Issue | API | 边界值 |
|---|---|---|
| #161877 | torch.nn.Conv1d | padding=INT64_MAX 溢出 |
| #169741 | torch.nn.ReplicationPad2d | padding=INT64_MAX 溢出 |
| #105302 | tf.raw_ops.TensorListSetItem | index=INT64_MAX 越界 |
| #104876 | tf.raw_ops.GatherV2 | axis 越界 |
| #166405 | torch.nn.functional.batch_norm | eps=-1 |
| #102492 | tf.raw_ops.NearestNeighbors | k=-1 |
| #104796 | tf.raw_ops.ResourceApplyAdagradV2 | var float32 vs lr float64 |
| #175978 | torch.nn.lstm_cell | input batch6 vs hidden3 |

**7 个语义功能边界（历史 `similar=True` 但 `direct=False`，LLM 类比）：**

| Issue | API | 边界值（功能 × 值） | LLM 命中(5轮) |
|---|---|---:|---:|
| #169255 | torch.nn.quantized.Conv2d | 量化 + stride=0 | 5/5 |
| #161874 | torch.nn.quantized.Conv2d | 量化 + stride 极大 + backward hook | 4/5 |
| #161935 | torch.jit.trace_module.register_parameter | CUDA 张量注册到 CPU 模型 | 4/5 |
| #142834 | torch.ops.aten.replication_pad2d_backward | zero-channel grad × backward | 5/5 |
| #173516 | torch.nn.MaxPool2d | int64 输入 × CUDA 后端 | 2/5 |
| #173250 | torch.nn.ConvTranspose1d | complex64 + Inductor 后端 | 2/5 |
| #161769 | torch.linalg.matrix_rank | complex64 + float16 容差 | 0/5 |

## 3. 历史匹配（确定性，SEM=0）

历史对 8 个参数值边界**直接命中**（同参数+同值类在语料出现）。对 7 个语义功能边界，历史里
有"相似"的分量（如 stride=0、量化 bug、int64 bug、backward bug、CUDA bug 各出现过），但
**没有该功能组合**（量化 Conv2d+stride=0、int64×CUDA 的 MaxPool2d、backward+zero-channel 等），
故 `direct=False`、`similar=True`。

**历史触发率 = 8 / 15 = 53%，SEM = 0。**

## 4. LLM 语义类比（温度 0.7，5 轮，SEM≠0）

LLM 对 7 个语义功能边界做类比推断（参考历史边界形态，把"量化/后端/backward/设备/复杂dtype"
与病态取值交叉组合），每轮命中数：

| 轮次 | 1 | 2 | 3 | 4 | 5 | 均值 |
|---|---|---|---|---|---|---|
| 命中/7 | 5 | 4 | 5 | 5 | 3 | **4.4** |

## 5. 消融最终数据（含 SEM）

| 边界来源 | 触发率 | SEM |
|---|---:|---:|
| document-derived（基线） | 0 / 15 = 0% | 0 |
| historically-derived | **8 / 15 = 53%** | **0**（确定性） |
| **LLM + 历史** | **12.4 / 15 = 83%** | **0.027**（LLM 贡献 4.4±0.37/7） |

**结论**：文档基线 0；历史只覆盖**参数值边界**（8/15，确定性，SEM=0）；LLM 通过**语义类比**
把**功能状态 × 参数值**的组合推断出来（量化+stride、int64×CUDA、backward+zero-channel、
设备错配等），历史里只有相似分量、无直接组合。LLM 温度非 0 → 触发率有方差 → **SEM 非零
（0.027）**，而历史 SEM=0。排序：**LLM（补齐后 12.4/15）> 历史（8/15）> 文档（0）**。

## 6. 可复现产物

| 文件 | 内容 |
|---|---|
| `historical_bug_corpus.jsonl` | 643 个历史 bug |
| `ablation_semantic.py` | v2 实验脚本（参数值 vs 语义功能 + SEM） |
| `ablation_semantic.json` | 逐 bug 历史命中/LLM 各轮/触发率/SEM |
