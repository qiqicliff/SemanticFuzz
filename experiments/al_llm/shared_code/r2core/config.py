"""r2 全局配置：路径、环境、LLM、并发与内存策略。

所有"可调参数"集中在 DEFAULTS；可用环境变量 ``R2_<KEY>``（大写）覆盖，
也可在命令行用 ``--set key=value`` 逐腿覆盖。环境/工具路径写死为本机
绝对路径（与 exp/SF/src 现有实验保持一致）。
"""

import os

# ---------------------------------------------------------------------------
# 根目录
# ---------------------------------------------------------------------------
R2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK_ROOT = os.environ.get("R2_WORK_ROOT") or os.path.join(R2_ROOT, "work")
DATASET_DIR = os.path.join(R2_ROOT, "datasets")
REF_DIR = os.path.join(R2_ROOT, "references")

# SF 方法源码（r2 复用其算法实现，只重写实验编排/监控/覆盖率）
SF_SRC = "/home/zhourongkui/work/2026/SF/sf3/src"

LIBS = ["pytorch", "tensorflow", "oneflow"]
LIB_SHORT = {"pytorch": "torch", "tensorflow": "tf", "oneflow": "oneflow"}
DATASETS = {
    "pytorch": os.path.join(DATASET_DIR, "pytorch_apis.jsonl"),
    "tensorflow": os.path.join(DATASET_DIR, "tensorflow_apis.jsonl"),
    "oneflow": os.path.join(DATASET_DIR, "oneflow_apis.jsonl"),
}

# ---------------------------------------------------------------------------
# 每个库的执行环境与 coverage source
#   python  : 覆盖率回放/程序执行环境（也是 SF 的 lib 环境）
#   source  : coverage.py --source 的包目录
#   cov_python : 覆盖率回放用的解释器（默认同 python）
# ---------------------------------------------------------------------------
ENVS = {
    "pytorch": {
        "python": "/home/zhourongkui/work/2025/DLF/cov0717/torch240/.venv/bin/python",
        "source": "/home/zhourongkui/work/2025/DLF/cov0717/torch240/.venv/"
                  "lib/python3.9/site-packages/torch",
        "import_line": "import torch",
    },
    "tensorflow": {
        "python": "/home/zhourongkui/work/2025/DLF/cov0717/tf_e/.venv/bin/python",
        "source": "/home/zhourongkui/work/2025/DLF/cov0717/tf_e/.venv/"
                  "lib/python3.10/site-packages/tensorflow",
        "import_line": "import tensorflow as tf",
    },
    "oneflow": {
        "python": "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python",
        "source": "/home/zhourongkui/.conda/envs/FreeFuzz/"
                  "lib/python3.9/site-packages/oneflow",
        "import_line": "import oneflow as flow",
    },
}

# 编排进程（需要 psutil + coverage + openai）：默认 FreeFuzz 环境三库齐全
ORCH_PYTHON = os.environ.get(
    "R2_ORCH_PYTHON",
    "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python")

# ---------------------------------------------------------------------------
# 基线工具
# ---------------------------------------------------------------------------
TOOLS = {
    "titanfuzz": {
        "home": "/home/zhourongkui/work/2024/TitanFuzz",
        "python": "/home/zhourongkui/.conda/envs/titanfuzz/bin/python",
        "model": "./facebook/incoder-1B",
        # 原始实验脚本(scripts/run.sh)使用 fix 种子目录
        "seed_dirs": {
            "pytorch": "codex_seed_programs/codex_torch_seeds/fix",
            "tensorflow": "codex_seed_programs/codex_tf_seeds/fix",
        },
        # 原始实验的 API 宇宙（data/<lib>_apis.txt，均有 fix 种子）
        "seed_dirs_fallback": {   # fix 缺失时的回退种子（仍属原方法种子）
            "pytorch": "codex_seed_programs/codex_torch_seeds/raw",
            "tensorflow": "codex_seed_programs/codex_tf_seeds/raw",
        },
        "lib_arg": {"pytorch": "torch", "tensorflow": "tf"},
    },
    "freefuzz": {
        "src": "/home/zhourongkui/work/2024/FreeFuzz/src",
        "python": "/home/zhourongkui/.conda/envs/FreeFuzz/bin/python",
        "conf": "/home/zhourongkui/work/2024/FreeFuzz/src/config/expr.conf",
        "lib_arg": {"pytorch": "torch", "tensorflow": "tf"},
        "intersect": {  # 方法固有限制：只能测其挖矿库收录的 API
            "pytorch": os.path.join(REF_DIR, "freefuzz", "torch_intersect.txt"),
            "tensorflow": os.path.join(REF_DIR, "freefuzz", "tf_intersect.txt"),
        },
    },
    "dfuzz": {
        "src": "/home/zhourongkui/work/2026/exp/tools/DFUZZ",  # 已打补丁版
        "orig": "/home/zhourongkui/work/2024/DFUZZ",
        "python": "/home/zhourongkui/.conda/envs/titanfuzz/bin/python",
        "full_lib": {"pytorch": "torch", "tensorflow": "tensorflow"},
        "entries": {
            "pytorch": ("gen_prompts_for_mutators_torch.py",
                        "outputs/torch", "Prompts.jsonl"),
            "tensorflow": ("gen_prompts_for_mutators_tf.py",
                           "outputs_tensorflow/tensorflow",
                           "Prompts_tensorflow.jsonl"),
        },
    },
    "mirrorfuzz": {
        "src": "/home/zhourongkui/work/2026/MirrorFuzz-main/MirrorFuzz/src",
        "python": "/home/zhourongkui/.conda/envs/mf/bin/python",
        "lib_arg": {"pytorch": "pytorch", "tensorflow": "tensorflow",
                    "oneflow": "oneflow"},
    },
}

# ---------------------------------------------------------------------------
# 统一 LLM 后端（Qwen3-80b-next, temperature=0）
# ---------------------------------------------------------------------------
LLM = {
    "api_key": "sk-M3mn6yRCnTkFPHx_5AR6nG0mRE-EB5JK2-QoLt3cQnNzRIhh6AADDJGh7yI",
    "base_url": "http://192.168.131.35:30001/v1",
    "model": "qwen3-next-80b-a3b-instruct",
    "temperature": 0.0,
}

# ---------------------------------------------------------------------------
# LLM 网关：全局并发预算 + max_tokens 钳制 + 熔断/健康看门狗
#   DFuzz/MirrorFuzz 等独立进程的 LLM 流量统一走本地网关（127.0.0.1:端口），
#   网关再转发到统一后端；防止多方法叠加 24 路并发把 vLLM 打挂。
# ---------------------------------------------------------------------------
LLM_PROXY = {
    "enabled": True,
    "port": 30002,               # 本地网关端口（客户端指向 127.0.0.1:30002/v1）
    "max_concurrency": 32,       # 全局在途 LLM 请求上限＝35 后端 vLLM max 并发 32，
                                 # 超过即在网关排队（不会压垮后端，也不会 429）
    "max_tokens": 2048,          # 所有请求钳制输出上限（MirrorFuzz 原版无上限）
    "probe_interval_s": 60,      # 健康探测间隔（真实推理请求）
    "probe_timeout_s": 30,       # 探测超时
    "breaker_after_fails": 3,    # 连续失败 N 次 → 熔断（拒收新请求）
    "hold_max_s": 3600,          # 熔断期间请求最长等待恢复时间，超时返回 503
    "forward_timeout_s": 600,    # 单请求转发超时
}

# ---------------------------------------------------------------------------
# 方法与库的能力矩阵
# ---------------------------------------------------------------------------
METHODS = {
    "sf": {"label": "SF", "libs": LIBS, "kind": "sf", "mode": "full"},
    "sf-no_boundary": {"label": "SF-NoBoundary", "libs": LIBS, "kind": "sf",
                       "mode": "no_boundary", "ablation": True},
    "sf-no_recombine": {"label": "SF-NoRecombine", "libs": LIBS, "kind": "sf",
                        "mode": "no_recombine", "ablation": True},
    # SF-Direct（RQ4 分叉消融）：与 SF 同一语义上游（help/extract/decompose
    # 从 SF 腿预置），仅生成提示词去掉"重组后语义单元"（参数类型/功能交互），
    # 其余（init_code/语法约束/强制要求/温度0）完全一致；变异与 SF 完全相同
    # （功能变体 + AST 边界白名单变异，AST-last + 成功门控）；覆盖率独立。
    "sf-direct": {"label": "SF-Direct", "libs": LIBS, "kind": "sf",
                  "mode": "no_recombine", "ablation": True},
    # LLM_abl（2026-11-19）：用更强 LLM（DeepSeek-v4-flash，非思考）直接
    # "API 模型 + 文档 -> 测试代码"，替代 SF 的分解重组 + 边界变异；后端
    # 执行与覆盖率与 SF 完全相同（fused + r2 覆盖率包装）。mode=llm_direct。
    "LLM_abl": {"label": "LLM-Abl", "libs": LIBS, "kind": "sf",
                 "mode": "llm_direct", "ablation": True},
    # gpt（2026-11-20）：同 LLM_abl 结构，生成 LLM = gpt-6-sol（LLM_ABL_BACKEND
    # 选择），独立腿目录（work/ablfull/gpt/<lib>）。
    "gpt": {"label": "GPT-Abl", "libs": LIBS, "kind": "sf",
            "mode": "llm_direct", "ablation": True},
    # 小规模三库×50API×3轮 直接 LLM 对比消融（2026-11-20，work/ablfull/llm）：
    # 与 LLM_abl 同一流水线/同一提示词/同一执行与覆盖率口径，唯一差异是生成
    # 模型；后端由 run_ablation.py 通过 LLM_ABL_BACKEND 指定（不改共享语义）。
    "llm-gpt": {"label": "DirectGPT", "libs": LIBS, "kind": "sf",
                "mode": "llm_direct", "ablation": True},
    "llm-glm": {"label": "DirectGLM", "libs": LIBS, "kind": "sf",
                "mode": "llm_direct", "ablation": True},
    "llm-ds41": {"label": "DirectDS41", "libs": LIBS, "kind": "sf",
                 "mode": "llm_direct", "ablation": True},
    # al_llm 消融（2026-12-23, paper/ecoop27/al_llm）：SF(Qwen80b) vs 更强
    # LLM 直生（dsv4 / glm-5.3-flash / gpt-6-sol）。提示词仅用与 SF 相同的
    # 语义模板信息 + 一句生成调用该 API 代码的提示词（SF_LLM_TEMPLATE_PROMPT=1）。
    "al-dsv4": {"label": "AL-DSV4", "libs": LIBS, "kind": "sf",
                "mode": "llm_direct", "ablation": True},
    "al-glm": {"label": "AL-GLM", "libs": LIBS, "kind": "sf",
               "mode": "llm_direct", "ablation": True},
    "al-gpt": {"label": "AL-GPT", "libs": LIBS, "kind": "sf",
               "mode": "llm_direct", "ablation": True},
    "sf-combos": {"label": "SF-Combos", "libs": LIBS, "kind": "sf",
                  "mode": "combos"},
    "sf-random": {"label": "SF-Random", "libs": LIBS, "kind": "sf",
                  "mode": "random", "ablation": True},
    "titanfuzz": {"label": "TitanFuzz", "libs": ["pytorch", "tensorflow"],
                  "kind": "baseline"},
    "freefuzz": {"label": "FreeFuzz", "libs": ["pytorch", "tensorflow"],
                 "kind": "baseline"},
    "dfuzz": {"label": "DFuzz", "libs": ["pytorch", "tensorflow"],
              "kind": "baseline"},
    "mirrorfuzz": {"label": "MirrorFuzz", "libs": LIBS, "kind": "baseline"},
}

# ---------------------------------------------------------------------------
# 默认参数（并发 / 内存 / 超时）
#   设计原则：一次只跑一个方法；重进程类并发小、单进程按 AS/RSS 双上限，
#   全局 MemGate 在可用内存不足时不放行新进程，紧急 watcher 在低于
#   mem_critical 时杀掉所有在册子进程，防止整机被拖入 swap（历史事故）。
# ---------------------------------------------------------------------------
DEFAULTS = {
    # --- 机器安全 ---
    "mem_floor_mb": 24000,          # 新重进程准入线（MemAvailable）
    "mem_critical_mb": 6000,        # 低于此值紧急杀全部在册子进程
    "disk_floor_gb": 2,             # 磁盘剩余下限：低于则等待空间（共享盘被写满时优雅等待）
    "disk_wait_max_s": 7200,        # 磁盘等待上限（秒），超时退出（进度已持久化）
    "mem_wait_max_s": 3600,         # memgate 最长等待
    "child_as_gb": 24,              # 子进程 RLIMIT_AS（0=不限）
    "cpu_reserve": 2,               # 编排/系统预留核数
    "llm_proxy_enabled": True,      # LLM 网关开关（DFuzz/Mirror 的 LLM 流量统一走网关）
    "llm_proxy_port": 30002,        # 本地 LLM 网关端口

    # --- 覆盖率回放 ---
    "cov_workers": 0,               # 0=按 MemAvailable/CPU 自动
    "cov_worker_cap": 8,
    "cov_ram_per_worker_mb": 12000,
    "cov_batch": 20,                # 每个 worker 子进程连续跑多少个程序
    "cov_program_timeout_s": 30,    # 单程序 alarm 超时
    "cov_batch_slack_s": 180,       # 子进程级超时余量（导入 + 清理）
    "cov_rss_cap_mb": 9000,         # 单个 worker 子进程 RSS 上限
    "cov_max_per_api": 0,           # 每 API 最多回放多少程序（0=不限）
    "cov_ignore_timeout_as_loose": True,

    # --- SF 变异执行（本文方法：保持低并发） ---
    "sf_mut_workers": 4,
    "sf_llm_workers": 8,            # SF 语义阶段 LLM 并发（SF/src MAX_WORKERS）
    "sf_fuzz_timeout_s": 60,        # 2026-11-10 批准下调 100→60：剩余队列多为毒案，砍 40% timeout 墙钟
    "sf_child_threads": 0,          # 0=按 worker 数自动均分
    "sf_child_as_gb": 24,
    "sf_func_mutate": 1,
    "sf_mirror_mutate": 1,        # Mirror 风格变异（边界值/类型/形状）
    "sf_mirror_workers": 8,       # Mirror 变异并行线程数
    "sf_ctx_mutate": 1,           # 确定性功能上下文变异（fctx：grad/compile/AMP/dtype，无 LLM）
    "sf_func2": 1,                # LLM 功能变异 v2（S_f 接地 + 场景菜单 + co_api 存在性校验）
    "sf_func2_workers": 8,
    "sf_param_cap": 16,           # 每变异目录参数边界变体上限（0=不限量=round-1 行为）
    "sf_ast": 1,                  # SF3：AST 边界变异总开关（0=纯种子+功能/语义变异，无 AST）
    "sf_ast_whitelist": 1,        # SF3：AST 边界变异白名单（输入点 API + 目标 API 参数）
    "sf_ast_after_success": 1,    # SF3：种子运行成功后才做 AST 变异（AST-last 门控）
    "sf_ast_file_prefix": "zz",   # SF3：AST 变体文件名前缀（排序位于 func_*/z9_* 之后）
    "sf_direct_fork": 0,          # SF-Direct 分叉（RQ4）：SF 主路径完成后同腿内
                                  # 生成"去重组语义"direct 种子 + 同变异 +
                                  # 独立覆盖率（cov_parts_direct/coverage_direct）
    "sf_func_max": 8,             # 每 API 功能变异（func2）LLM 变体上限
    "sf_gen_variants": 3,         # generate 阶段每参数分区的种子变体数（语义多样性）
    "sf_mut_seed_workers": 8,       # 种子处理（apiFuzz）并行线程数
    "sf_batch_dirs": 8,            # 融合执行批大小（每子进程执行多少目录）
    "sf_attempt_timeout_s": 43200,  # 单次 worker 尝试上限（12h）
    "sf_stall_timeout_s": 1800,     # 心跳停滞判死（30min）
    "sf_max_attempts": 20,
    "sf_api_timeout_s": 600,        # 单 API LLM 阶段硬上限（超时记失败继续）

    # --- LLM_abl（2026-11-19，DeepSeek-v4-flash 直生测试代码消融臂） ---
    "sf_exec_poison_file": "",   # 执行级毒化目录清单（JSON dir basename 列表，
                                # 见 fused_fuzz._exec_poison：反复僵死/超时/OOM 跳过）
    "sf_poison_api_file": "",    # LLM 生成阶段跳过清单（JSON API 名列表）

    # --- TitanFuzz（严格对齐 repo scripts/run.sh 原始实验配置） ---
    "titanfuzz_workers": 0,         # 0=按空闲 GPU/内存自动
    "titanfuzz_worker_cap": 8,
    "titanfuzz_gpus": "auto",       # auto 或显式 "0,3"
    "titanfuzz_gpu_mem_mb": 8500,   # 上一版参数（fp32 预留）
    "titanfuzz_gpu_mem_mb_fp16": 6000,  # 上一版参数（fp16 预留）
    "titanfuzz_fp16": 0,            # 1=fp16 提速（非原配置，默认关闭）
    "titanfuzz_max_per_gpu": 2,     # 24GB 卡可放 2 个实例
    "titanfuzz_ram_per_worker_mb": 11000,
    "titanfuzz_budget_s": 60,       # 原版 --timeout 60：每 API 60s 生成预算
    "titanfuzz_batch_size": 30,     # 原版 --batch_size 30
    "titanfuzz_seed_pool": 10,      # 原版 --seed_pool_size 10
    "titanfuzz_max_valid": -1,      # 原版 --max_valid -1（不限，跑满 60s）
    "titanfuzz_only_valid": 1,      # 原版 --only_valid
    "titanfuzz_relaxargmut": 1,     # 原版 --relaxargmut
    "titanfuzz_seed_algo": "fitness",   # 原版 --seed_selection_algo
    "titanfuzz_mutator_algo": "ts",     # 原版 --mutator_selection_algo
    "titanfuzz_process_timeout_s": 900, # 进程墙钟（含模型加载）
    "titanfuzz_gpu_wait_s": 1800,   # auto 无空闲 GPU 时最长等待（秒）
    "titanfuzz_timeout_s": 900,     # 兼容旧 key
    "titanfuzz_rss_cap_mb": 16000,
    "titanfuzz_retries": 1,

    # --- FreeFuzz ---
    "freefuzz_workers": 0,          # 0=自动（每 worker RSS 4~16GB）
    "freefuzz_merge": 1,            # 归一化时每 API 合并为单文件回放（不丢覆盖率）
    "freefuzz_worker_cap": 8,
    "freefuzz_ram_per_worker_mb": 14000,
    "freefuzz_timeout_s": 3600,
    "freefuzz_rss_cap_mb": 16000,
    "freefuzz_iters": 1000,         # 原始配置；冒烟可 --set freefuzz_iters=5
    "freefuzz_gpus": "auto",
    "freefuzz_retries": 1,

    # --- DFuzz ---
    "dfuzz_shards": 0,              # 0=自动（genPrograms 分片并行）
    "dfuzz_shard_cap": 8,
    "dfuzz_ram_per_shard_mb": 6000,
    "dfuzz_llm_threads": 16,        # runPrompts 线程数（原 repo 硬编码 20；
                                    # 加 max_tokens 边界后 16 并发稳定）
    "dfuzz_llm_retries": 2,         # 单请求重试次数（原 toolkit 默认 5）
    "dfuzz_step_timeout_s": 3600,
    "dfuzz_gen_rss_mb": 14000,
    "dfuzz_max_attempts": 12,

    # --- MirrorFuzz ---
    "mirrorfuzz_shards": 0,         # 0=自动：按 API 分片并行（独立 run 树）
    "mirrorfuzz_shard_cap": 8,
    "mirrorfuzz_ram_per_shard_mb": 4000,
    "mirrorfuzz_timeout_s": 3600,   # 单次批跑上限（内置逐 API 续跑）
    "mirrorfuzz_total_timeout_s": 172800,
    "mirrorfuzz_rss_cap_mb": 16000,
    "mirrorfuzz_stall_attempts": 3,

    # --- 伴随监控 ---
    "monitor_interval_s": 5,       # 观察者刷新间隔（tqdm postfix 动态更新）
    "monitor_series_every_s": 30,   # coverage 时间序列表采样间隔
    "monitor_report_every_s": 600,  # coverage 全量 json 报告节流
    "monitor_history_every_s": 60,  # stats_history 落盘节流
}

_TRUE = {"1", "true", "yes", "on"}


def get(key, overrides=None):
    """读取参数：overrides > R2_<KEY> 环境变量 > DEFAULTS。"""
    if overrides and key in overrides:
        return overrides[key]
    env_key = "R2_" + key.upper()
    if env_key in os.environ:
        raw = os.environ[env_key]
        return _coerce(raw, DEFAULTS.get(key))
    return DEFAULTS[key]


def _coerce(raw, ref):
    if isinstance(ref, bool):
        return str(raw).lower() in _TRUE
    if isinstance(ref, int):
        try:
            return int(raw)
        except ValueError:
            return ref
    if isinstance(ref, float):
        try:
            return float(raw)
        except ValueError:
            return ref
    return raw


def overrides_from_pairs(pairs):
    """--set k=v 列表 -> 带类型推断的 dict。"""
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--set 需要 key=value: {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = _coerce(v.strip(), DEFAULTS.get(k.strip()))
    return out


def method_info(method):
    if method not in METHODS:
        raise SystemExit(f"未知方法 {method}；可选: {', '.join(METHODS)}")
    return METHODS[method]


def check_method_lib(method, lib):
    info = method_info(method)
    if lib not in info["libs"]:
        raise SystemExit(
            f"方法 {method} 不支持 {lib}（原始方法仅覆盖 "
            f"{', '.join(info['libs'])}）")
    return info


def env_for(lib):
    return ENVS[lib]


def leg_dir(method, lib, work_root=None, tag=None):
    """<work_root>/[tag/]<method>/<lib>"""
    root = work_root or WORK_ROOT
    parts = [root]
    if tag:
        parts.append(tag)
    parts += [method, lib]
    return os.path.join(*parts)

