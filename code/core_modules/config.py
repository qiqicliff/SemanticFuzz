"""
SF/src 统一配置：路径 / LLM 端点 / 阈值。

流水线五个阶段（语义分解 → 全组合重组 → 语法剪枝 → 测试代码生成 → 变异测试）：
    step1  帮助信息收集（help）
    step2  5 类语义提取（extract，LLM）
    step3  取值空间枚举 + 兼容性标注（decompose，LLM）
    step4  全组合 C_full = V_d x V_c x V_p x V_f x V_e（recombine，确定性）
    step5  语法错误剪枝 U = {c in C_full | Phi(c)}（prune，确定性）
    gen    逐组合生成测试代码（generate，LLM）
    fuzz   AST 变异 + 执行（main，DLF_LLM_old 变异方法）

组合计数逻辑与 SF/evaluate/unit 的 step4_recombine/step5_prune 严格一致，
在 unit 的 seed（extract/decompose/help）下可复现 report.md 的全部数量结果。
"""

import os
import sys

# ============================================================================
# 目录布局
# ============================================================================
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SRC_DIR, "output")

# unit 参考实现（用于 --verify 复现 report.md；种子即其 output 下的中间结果）
UNIT_REF_DIR = "/path/to/work/2025/SF/evaluate/unit"
UNIT_OUTPUT_DIR = os.path.join(UNIT_REF_DIR, "output")
UNIT_REPORT = os.path.join(UNIT_OUTPUT_DIR, "report.md")

# 输入 API 种子（与 unit 相同的种子文件）
PT_SEED = "/path/to/work/2025/SF/PT/pytorch_api_seed.jsonl"
TF_SEED = "/path/to/work/2025/SF/TF/tf_api_seed.jsonl"

# ============================================================================
# 各阶段中间结果（output/ 下，逐阶段可续跑）
# ============================================================================
PT_HELP = os.path.join(OUTPUT_DIR, "pt_help.jsonl")
TF_HELP = os.path.join(OUTPUT_DIR, "tf_help.jsonl")
PT_EXTRACT = os.path.join(OUTPUT_DIR, "pt_extract.jsonl")
TF_EXTRACT = os.path.join(OUTPUT_DIR, "tf_extract.jsonl")
PT_DECOMPOSE = os.path.join(OUTPUT_DIR, "pt_decompose.jsonl")
TF_DECOMPOSE = os.path.join(OUTPUT_DIR, "tf_decompose.jsonl")
PT_COMBOS = os.path.join(OUTPUT_DIR, "pt_combos.jsonl")
TF_COMBOS = os.path.join(OUTPUT_DIR, "tf_combos.jsonl")
PT_PARTITION = os.path.join(OUTPUT_DIR, "pt_partition.jsonl")
TF_PARTITION = os.path.join(OUTPUT_DIR, "tf_partition.jsonl")

# OneFlow（种子为 API 清单，help 需在含 oneflow 的解释器内收集；
# 运行驱动可重定向到自己的结果目录）
OF_SEED = os.path.join(OUTPUT_DIR, "of_seed.jsonl")
OF_HELP = os.path.join(OUTPUT_DIR, "of_help.jsonl")
OF_EXTRACT = os.path.join(OUTPUT_DIR, "of_extract.jsonl")
OF_DECOMPOSE = os.path.join(OUTPUT_DIR, "of_decompose.jsonl")
OF_COMBOS = os.path.join(OUTPUT_DIR, "of_combos.jsonl")
OF_PARTITION = os.path.join(OUTPUT_DIR, "of_partition.jsonl")

ANALYSIS_JSON = os.path.join(OUTPUT_DIR, "analysis.json")
REPORT_MD = os.path.join(OUTPUT_DIR, "report.md")

# 测试代码生成目录（generate 阶段产物，即 fuzz 阶段的种子目录）
SEED_CODE_DIR = os.path.join(OUTPUT_DIR, "seeds")


def lib_files(lib: str) -> dict:
    """返回某个库（'pytorch' | 'tensorflow'）各阶段的文件路径。"""
    if lib == "pytorch":
        return {"seed": PT_SEED, "help": PT_HELP, "extract": PT_EXTRACT,
                "decompose": PT_DECOMPOSE, "combos": PT_COMBOS,
                "partition": PT_PARTITION}
    if lib == "tensorflow":
        return {"seed": TF_SEED, "help": TF_HELP, "extract": TF_EXTRACT,
                "decompose": TF_DECOMPOSE, "combos": TF_COMBOS,
                "partition": TF_PARTITION}
    if lib == "oneflow":
        return {"seed": OF_SEED, "help": OF_HELP, "extract": OF_EXTRACT,
                "decompose": OF_DECOMPOSE, "combos": OF_COMBOS,
                "partition": OF_PARTITION}
    raise ValueError(f"Unknown library: {lib}")


# ============================================================================
# LLM 端点（分解/提取为重文档分析任务 -> 80B；见 global_config.ENDPOINTS）
# ============================================================================
EXTRACT_ENDPOINT = "qwen_80b"
DECOMPOSE_ENDPOINT = "qwen_80b"
GEN_ENDPOINT = "qwen_80b"
INIT_CODE_ENDPOINT = "qwen_80b"

EXTRACT_MAX_TOKENS = 8192   # 大文档 API（如 torch.optim.Adam）完整 JSON 可超 4096，截断即解析失败
DECOMPOSE_MAX_TOKENS = 8192
EXTRACT_TIMEOUT = 180
DECOMPOSE_TIMEOUT = 240
HELP_MAX_CHARS = 12000

# ============================================================================
# 流水线控制
# ============================================================================
MAX_WORKERS = int(os.environ.get("SF_MAX_WORKERS") or 8)   # LLM 并发线程数
SAMPLE_LIMIT = None       # None = 全部 API；int = 每库前 N 个

# 生成代码的策略（generate.gen_prompt 与 utils.generate_initial_code 共用，
# 避免两处漂移）：
#   1) 断言策略：精确数值断言会立刻杀死几乎所有变体，非必要不使用；
#      用结构/不变量校验保证测试有效性，同时保留变体存活空间；
#   2) 字面量策略：被测 API 调用的参数直接写字面量（数值/布尔/字符串/
#      列表/dtype 等），AST 变异（DLF_LLM_old）只变异调用处的字面量实参，
#      先赋中间变量再传入会导致无可变异点。
PROMPT_CODE_POLICY = (
    "断言策略：避免精确数值断言（如 assert_close/全等比较具体数值），非必要不使用；"
    "优先使用结构与不变量校验（shape、dtype、类型、非空、取值范围、往返一致性、"
    "异常类型等）；仅当文档给出确定结论时才断言精确值。"
    "字面量策略：被测 API 调用的参数值直接以字面量写在调用处"
    "（数值、布尔、字符串、列表、dtype 等），不要先赋给中间变量再传入。"
    "环境版本策略：测试代码必须在当前安装的库版本下以默认执行模式直接运行；"
    "只使用上方语义信息中出现的 API 与参数，不要凭记忆补充文档之外的调用；"
    "禁止已废弃的旧版习语（如 TensorFlow 的 tf.Session/tf.placeholder/sess.run/"
    "tf.compat.v1 图模式写法），除非被测 API 本身就是它们；"
    "语义信息若含旧版示例，改写为当前版本的等价形式。"
)

# 论文口径的 API 总数（1992 PyTorch + 4403 TensorFlow = 6395）。
# 失败/缺失的种子 API 以全零 unsupported 记录补齐，保证总数精确一致。
TOTAL_APIS = {"pytorch": 1992, "tensorflow": 4403}

# ============================================================================
# 变异脚本执行解释器（fuzz_api 用；需含 torch/tensorflow）。
# 默认 FreeFuzz conda 环境，可用环境变量 SF_FUZZ_PYTHON 覆盖。
FUZZ_PYTHON = os.environ.get("SF_FUZZ_PYTHON") or \
    "/path/to/.conda/envs/FreeFuzz/bin/python"
if not os.path.exists(FUZZ_PYTHON):
    FUZZ_PYTHON = sys.executable

# 变体执行并发上限与单变体超时（秒）。无界并行会让数十个进程同时导入
# torch/tensorflow 造成 CPU 争抢与伪超时；默认 16 按 48 核/125GB 机器取值，
# 可用环境变量 SF_FUZZ_WORKERS / SF_FUZZ_TIMEOUT 覆盖。
# 提速（2026-11-09 实测）：并发地板 32。基线 16 路时 48 核仅 36% busy、
# RAM 余 80GB（每路 = 1 batch 进程 + 1 case 子进程 ≈1.5GB）；32 路 =
# 32 核 + ≈47GB（含 D 状态孤儿余量 ≈75GB/125GB），安全。child_thread_cap
# 随之 3->1（48//32）：单线程 case 不再浪费 2 线程，总线程 32 < 48 核。
# 地板 40->16->4（2026-11-20）：TF 腿每 batch import≈3.9GB（非 PT 的 1.5GB），
# 与并行实验叠加时峰值 95-112GB，反复触发内核 OOM(rc=-9)，每次损失
# 12-60min 启动扫描。地板降到 4，让 sf_mut_workers / SF_FUZZ_WORKERS
# 真正决定池大小（配合 fused_fuzz 的内存闸门按可用内存控流）。
FUZZ_MAX_WORKERS = max(4, int(os.environ.get("SF_FUZZ_WORKERS") or 16))
FUZZ_TIMEOUT = int(os.environ.get("SF_FUZZ_TIMEOUT") or 100)

# ---------------------------------------------------------------------------
# 子进程 CPU 预算：执行子进程的线程池上限注入。
# DL 框架默认按全部核开线程池（TF intra-op 默认 = 核数），FUZZ_MAX_WORKERS
# 路并发时线程总数 = 16×核数，共享机器上把 load 推到远超核数会拖死系统
# （2026-10-21 服务器卡死事故的放大器）。按 worker 数均分核数后，子进程
# 线程总占用 ≈ 核数；真实算力配额不变（过订阅下每路本来也只有 ~核数/16）。
# SF_CHILD_THREADS 显式覆盖每子进程线程数；=0 关闭注入。
# ---------------------------------------------------------------------------
_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
)


def child_thread_cap() -> int:
    """单执行子进程的线程池上限；0 表示不注入。"""
    raw = os.environ.get("SF_CHILD_THREADS", "").strip()
    if raw == "0":
        return 0
    if raw:
        return max(1, int(raw))
    return max(1, (os.cpu_count() or 8) // max(1, FUZZ_MAX_WORKERS))


def child_thread_env() -> dict:
    """子进程环境副本：注入线程上限（不覆盖用户显式设置的同名变量）。"""
    env = dict(os.environ)
    cap = child_thread_cap()
    if cap <= 0:
        return env
    for key in _THREAD_ENV_KEYS:
        env.setdefault(key, str(cap))
    return env

# 融合变异执行（fused_fuzz）：同一 API 的全部变体融进一个落盘的
# __fused__.py，进程内逐案 try/except + alarm 截获——整个 API 只付一次
# torch/tensorflow 导入成本（逐变体模式每变体各付一次）。统计口径与
# 逐变体模式等价（fused_fuzz 模块文档有映射表）。SF_FUZZ_FUSED=0 退回
# 逐变体子进程模式。
FUZZ_FUSED = os.environ.get("SF_FUZZ_FUSED", "1") != "0"

# LLM 功能变异（func_mutator）：变异阶段的第二维度。参数变异基于数据
# 结构边界（mutation_algorithms，无 LLM）；功能变异由 LLM 大胆枚举——
# 只做功能：核心功能的不同触发路径 + 多 API 调用组合，不涉及参数取值
# 组合，与分解阶段的"严格依据文档"互补。每 API 一次枚举，物化到首个
# 种子的变异目录，由 fused_fuzz 统一执行。SF_FUNC_MUTATE=0 关闭。
FUNC_MUTATION = os.environ.get("SF_FUNC_MUTATE", "1") != "0"
FUNC_MUTATE_MAX = int(os.environ.get("SF_FUNC_MAX") or 8)   # 每 API 变体上限
FUNC_MUTATE_ENDPOINT = GEN_ENDPOINT                         # 复用 qwen_80b
# Mirror 风格变异（第三维度：LLM 引导的边界值/类型/形状），SF_MIRROR_MUTATE=0 关闭。
MIRROR_MUTATION = os.environ.get("SF_MIRROR_MUTATE", "1") != "0"

# 确定性功能上下文变异（fctx_mutator）：grad/compile/inference/AMP/dtype
# 六种功能上下文的确定性物化（无 LLM），PT round-2 优化项。SF_CTX_MUTATE=0 关闭。
FCTX_MUTATION = os.environ.get("SF_CTX_MUTATE", "1") != "0"

# 形状类参数变异取值表切换（SF_GUARD_SHAPE，默认开）：shape/size/dim/num 等
# 语义参数的 int 变异值不用 2**63-1（实测 OOM/巨分配 8k+ 例），改用 [0,1,-1,2,4096]。
GUARD_SHAPE_AWARE = os.environ.get("SF_GUARD_SHAPE", "1") != "0"

# 每变异目录的参数边界变体落盘上限（SF_PARAM_CAP，0=不限量=round-1 行为）。
PARAM_VARIANT_CAP = int(os.environ.get("SF_PARAM_CAP") or 0)

# SF3：AST 边界变异白名单（只对"输入点 API + 测试目标 DL API"的参数做
# 边界替换；其余调用与 assig_* 赋值点跳过，见 ast_targets.py）。
AST_WHITELIST = os.environ.get("SF_AST_WHITELIST", "1") != "0"
# SF3：AST 变异后置开关——种子（0_seed.py）执行成功后才做 AST 边界变异
# （AST 永远放最后；失败种子不生成 AST 变体，省样本预算）。
AST_AFTER_SUCCESS = os.environ.get("SF_AST_AFTER_SUCCESS", "1") != "0"
# SF3：AST 边界变体文件名前缀。默认 "zz"：在变异目录中排序位于
# func_*/m_*/z9_* 之后（'zz' > 'z9' > 'func'），保证 AST-last 两阶段
# 物化时新增 AST 文件只把 case 序号往后追加，不改变既有文件序号
# （fused 执行按 case 序号断点续跑，序号错位会错配结果）。
AST_FILE_PREFIX = os.environ.get("SF_AST_FILE_PREFIX", "zz")

# 重组 / 剪枝控制（与 unit 保持一致）
# ============================================================================
# 折叠维度（same-dtype 组 + 独立参数）联合枚举超过该值时退化为估计值。
ENUM_CAP = 500_000

# 功能场景数上限（V_f）。类的方法列表是独立 API，不算本 API 的行为。
MAX_FUNCTIONALITY = 8

# 每个API实际落盘的参数划分（组合）上限。计数阶段不受影响（仍精确计数）；
# 该上限只约束 generate 阶段的枚举规模，防止全组合爆炸。
MAX_PARTITIONS_PER_API = 128
