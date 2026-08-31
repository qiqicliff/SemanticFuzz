# SemanticFuzz 实验可复现性详细配置说明（回应基线对比可复现性质疑）

## 1 研究与基线方法整体说明

本文所提 SemanticFuzz 为面向深度学习框架的 API 层级模糊测试工具，为保证基线对比的公平性、可复现性与严谨性，本实验统一选取当前主流的四类 SOTA API 级模糊测试工具作为对比基线，包括 FreeFuzz、DeepREL、TitanFuzz、DFuzz。所有基线方法均严格复用官方开源代码，无自定义修改、无策略微调，统一适配本文实验软硬件环境与测试规则，彻底规避实验变量干扰。针对审稿人提出的基线版本、提交记录、提示词、模型参数、超时策略、硬件隔离、测试用例生成、崩溃分类、去重与重放流程等缺失细节，下文进行完整、精细化补充说明。

## 2 基础运行环境配置（全方法统一，硬件完全隔离）

本章节所有配置对 SemanticFuzz 及四类基线方法全局生效，保证所有对比实验环境完全一致，实现硬件、软件、基础参数全维度隔离对齐。

### 2\.1 硬件环境

所有实验均在统一物理服务器中独立运行，硬件资源独占、无抢占干扰，具体配置如下：

- **CPU**：AMD EPYC 7282，整机内存 128G，全程独占资源，无多任务抢占

- **GPU**：单块 NVIDIA A800 显卡，独立显存 50GB，所有方法均使用单卡运行，无多卡调度差异

### 2\.2 软件与框架版本

固定深度学习框架版本，所有基线方法与本文方法统一适配，无版本兼容差异：

- PyTorch 版本：v2\.4\.1

- TensorFlow 版本：v2\.17\.0

- Python 运行环境：适配各框架稳定版本，全局统一依赖库基础版本

### 2\.3 通用固定超参数（全方法统一）

- **随机种子**：全局固定随机种子为 42，覆盖框架初始化、测试用例生成、变异采样、随机筛选全流程，彻底固定实验随机性

- **LLM 通用配置**：本文方法（SemanticFuzz）统一采用 **Qwen2\.5\-Coder\-7B（Qwen/Qwen2\.5\-Coder\-7B\-Instruct，4-bit）**，模型从 Hugging Face 官方仓库下载并本地部署，杜绝在线调用网络波动干扰；模型温度参数设置为 0，完全消除生成随机性，保证结果可复现；**TitanFuzz 保持其官方默认 `facebook/incoder-6B`（InCoder-6B）不变**

- **备选 LLM（突变合成消融）**：CodeLlama-7B-Instruct（4-bit）、CodeGemma-7B-Instruct（4-bit）；**边界相似度嵌入**：Qwen3-8b-embedding

- **实验重复机制**：所有实验组均独立重复实验 5 次，通过多轮重复实验开展统计分析，计算均值与方差，提升实验结果可靠性，规避单次实验偶然误差

- **最大变异次数**：全局限制单测试用例变异次数不超过 10 次，统一变异终止条件

## 3 基线方法版本与源码复现规范

本次选用的四类基线方法开源仓库均仅有唯一正式发布版本，无多分支迭代差异，实验严格遵循官方默认配置，完整复用原始代码、提交哈希、提示策略与核心参数，未进行任何自定义修改。

- **FreeFuzz**：复用官方开源主干版本https://github.com/ise-uiuc/FreeFuzz.git，严格采用仓库默认配置文件，保留原生变异策略（值变异、类型变异、数据库变异全部开启）、超时阈值、API 遍历规则，无参数微调

```sh
MongoDB database configuration.
[mongodb]
# your-mongodb-server
host = 127.0.0.1
# mongodb port
port = 27017 
# name of pytorch database
torch_database = freefuzz-torch
# name of tensorflow database
tf_database = freefuzz-tf
Output directory configuration.
[output]
# output directory for pytorch
torch_output = torch-output
# output directory for tensorflow
tf_output = tf-output
Oracle configuration.
[oracle]
# enable crash oracle
enable_crash = true
# enable cuda oracle
enable_cuda = true
# enable precision oracle
enable_precision = true
# float difference bound: if |a-b| > bound, a is different than b
float_difference_bound = 1e-5
# max time bound: if time(low_precision) > bound * time(high_precision),
# it will be considered as a potential bug
max_time_bound = 10
# only consider the call with time(call) > time_thresold
time_thresold = 1e-3
Mutation stratgy configuration.
[mutation]
enable_value_mutation = true
enable_type_mutation = true
enable_db_mutation = true
# the number of times each api is executed
each_api_run_times = 1000
```

- **DeepREL**：使用官方唯一开源版本https://github.com/ise-uiuc/DeepREL.git，完整保留其专属的 API 关系推理机制、种子筛选逻辑与测试执行规则，适配本文统一框架版本与硬件环境

```sh
MongoDB database configuration.
[mongodb]
# your-mongodb-server
host = 127.0.0.1
# mongodb port
port = 27017 
# name of pytorch database
torch_database = torch
# name of tensorflow database
tf_database = tf
DeepREL configuration
[DeepREL]
test_number = 1000
top_k = 10
iteration = 10
```

- **TitanFuzz**：采用官方开源正式版本https://github.com/ise-uiuc/TitanFuzz.git，沿用原生 LLM 提示工程策略、种子程序生成与演化变异流程，**保持官方默认 `facebook/incoder-6B`（InCoder-6B）模型不变**

    -  64-core workstation with 256 GB RAM and running Ubuntu 20.04.5 LTS with 4 NVIDIA RTX A6000 GPUs. If you run on diferent GPUs and encountered OOM issues with the default generation batch size (30), you may consider setting a smaller batch size by changine the BATCH_SIZE=30

- **DFuzz**：基于官方唯一开源版本复现，完全保留其模糊测试调度逻辑、用例生成与异常检测规则
```sh
{
    "api_keys": [
        ""
    ],
    "api_base": "https://api.openai.com/v1"
}

Step I: Context-Free Edge Case Extraction
Corresponding to the "edge_case_extraction" folder, used to extract edge cases from PyTorch source code.

Step II: Get API Description
Corresponding to the "get_api_reference" folder, used to generate the description for the target APIs.

Step III: Edge Case-Based Mutation
Corresponding to the "gen_program" folder, used to generate initial programs and perform edge case-based mutation.
```

所有基线方法的非方法特异性配置（硬件、框架版本、随机种子、LLM 模型、重试机制等）均与 SemanticFuzz 完全一致，仅保留各方法原生核心算法与策略差异，保证对比实验的变量唯一性。

## 4 测试预算与超时运行策略（精细化统一规则）

针对不同类型基线方法的运行特性，设置差异化且固定的时间预算，所有规则全局透明、可复现：

### 4\.1 全局 API 测试预算

所有方法单 API 单次测试预算固定为 600s，单 API 测试时长严格上限管控，杜绝时长不一致导致的结果偏差。

### 4\.2 全局最大运行时长

- **非 LLM 类基线方法**（FreeFuzz、DeepREL、DFuzz）：运行效率较高，按库差异化设置最长运行时长：**PyTorch 8h、TensorFlow 12.5h**（OneFlow/PaddlePaddle 同为 12.5h；TF/OF/PD API 数量更多，故差异化分配）

- **LLM 类基线方法（含 SemanticFuzz、TitanFuzz 等）**：模型推理耗时更长，同样按库差异化分配：**PyTorch 8h、TensorFlow 12.5h、OneFlow 12.5h、PaddlePaddle 12.5h**

## 5 API 筛选与过滤规则（统一筛选标准）

为统一所有方法的测试 API 范围，规避无效 API 干扰，制定标准化 API 过滤规则，全方法通用：

### 5\.1 有效 API 定义

可正常获取官方 API 文档、支持语义解析与语义解构、可完成语义提取与种子生成的 API，判定为可用有效 API。

### 5\.2 过滤剔除规则

- 过滤所有已被框架官方弃用、标注 deprecated 的 API

- 剔除单测试文件无法适配、无法独立编译运行的 API

- 对非算法设计缺陷导致的超时、偶然崩溃 API 进行临时弃用，提升整体测试效率，同时记录所有剔除 API 明细，保证实验可追溯

### 5\.3 测试 API 总量

本次实验覆盖 PyTorch（v2\.4\.1）**1,992** 个有效 API、TensorFlow（v2\.17\.0）**4,403** 个有效 API，所有对比方法均在完全一致的 API 集合（`api_list/API.txt`，仅含 API 名称）上开展测试。

## 6 失败处理与重试机制（Failure\-handling Rules）

所有基线方法与本文方法采用完全统一的异常处理、重试与无效用例判定规则，标准化崩溃分类与筛选逻辑：

### 6\.1 无效用例判定与丢弃规则

存在以下三类情况的测试程序直接标记为无效用例，直接丢弃，不纳入有效结果统计，且不重复生成：代码编译失败、程序运行时主动崩溃、运行时长超出单 API 600s 超时限制。

### 6\.2 自动重试机制

针对非程序缺陷类偶然异常，启动固定重试策略：出现 API 调用临时报错、网络短暂故障时，保留原有测试种子，自动触发重试，最大重试次数为 2 次；若连续 2 次重试仍失败，则直接放弃该测试用例，终止当前种子的测试流程。

### 6\.3 失败记录与统计标准

所有失败、超时、重试异常均分类记录错误日志，细化区分编译错误、运行崩溃、超时异常、API 调用异常、网络故障等类型；所有异常用例均不计入有效执行程序数量与最终实验指标，保证指标统计口径统一。

## 7 测试用例去重与重放流程

### 7\.1 去重标准

以「API 调用路径\+核心参数组合\+代码语义结构」为去重依据，剔除完全同质化、无变异差异的重复测试用例，避免重复统计无效样本，保证有效用例统计精准性。

### 7\.2 结果重放流程

所有实验结果均支持完整重放：固定全局种子、复刻软硬件环境、复用统一超时与重试规则、保留原始提示词与模型参数；5 次重复实验分别留存日志文件、用例文件与异常记录，可随时复现单轮、多轮实验结果，保证对比结果真实可信。

## 8 LLM 消融实验选型依据

本文在模型选型阶段，对多款主流开源 LLM 开展消融实验，在完全一致的软硬件环境、测试预算、API 范围与异常处理规则下，对比不同模型的语义解构、种子生成、语义边界变异能力，最终筛选出综合表现最优的 Qwen2\.5\-Coder\-7B 作为固定模型，全程用于本文方法与基线方法的代码生成、语义解析流程，保证模型变量统一。

## 9 可复现性总结

本文所有基线对比实验均实现**全维度配置统一、规则透明、流程可追溯**：硬件资源独占隔离、软件版本固定、随机种子全局统一、时间预算差异化固定、失败与重试规则标准化、API 筛选口径一致、模型参数与提示策略统一，且所有基线方法均复用官方默认配置无自定义改动。上述完整配置可完全支撑实验结果的可复现性，有效解决基线对比细节缺失、结果说服力不足的问题。

