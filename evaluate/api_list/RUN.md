# RUN.md — API 清单（全量 / 采样 / 专用子集）

`api_list/` 为**数据目录**（无独立执行脚本），各集合由 `01_Setup_Artifacts_Dataset/framework_code/run.py`
（step1 API 枚举 + 采样）与 `../01_Setup_Artifacts_Dataset/api_seeds/step1_help_msg.py` 生成；
40-benchmark / FlashFuzz 等子集由对应实验的筛选逻辑（help 长度、工具口径）产出。

## 生成命令
```bash
export PYTHONPATH=01_Setup_Artifacts_Dataset/framework_code:.
python3 -m framework_code.run --lib pytorch --sampled 100    # PT 全量 1992 / 随机 100
python3 -m framework_code.run --lib tensorflow --sampled 100  # TF 全量 4403
python3 -m framework_code.run --lib oneflow --sampled 100    # OF 904
python3 -m framework_code.run --lib paddle --sampled 100      # PD 1757
# help>1000 子集 / C++ 测试集 / FlashFuzz 口径由实验脚本过滤生成
```

## 口径说明
| 文件 | 含义 |
|---|---|
| `API_pt.txt`=1992 / `API_tf.txt`=4403 / `API_oneflow.txt`=904 / `API_paddle.txt`=1757 | 四库全量 |
| `API_pt_100.txt`/`API_tf_100.txt`/… | 随机 100 采样 |
| `API_pt_40benchmark.txt`/… | 40-API benchmark（PT 25 + TF 15） |
| `API_pt_1455.txt`=1,455 / `API_tf_2340.txt`=2,340 | C++ 测试集 |
| `API_pt_833_help1000.txt`=833 / `API_tf_1784_help1000.txt`=1,784 | help_msg>1000 子集 |
| `API_pt_1271_flashfuzz.txt`=1,271 / `API_tf_786_flashfuzz.txt`=786 | FlashFuzz 口径 |
| `API_bug_pt.txt`/`API_bug_tf.txt`/`API_bugs.txt` | bug 触发 API 子集 |

## 复现对应
论文 §5 数据集配置（表 tab-dataset）与各实验的 API 口径。
