"""LLM 功能变异：变异阶段的"API 功能"维度，与参数边界变异互补。

方法定位（意图 + 调用序列）：
    参数变异  数据结构边界值，确定性、无 LLM（mutation_algorithms.py）
    功能变异  基于"意图 + 调用序列"探索 API 语义空间，对测试程序做两类
              变异（每个变体同时给出，缺一不可）：
              1) 场景枚举（意图维度）：枚举当前 API 不常用的使用场景；
              2) 调用序列变换（序列维度）：枚举一个经常和该 API 相互调用
                 的 API，在种子调用序列中新增对它的真实调用。
              变体的功能描述口径："新增 <co_api> 调用，应用于 <场景> 场景"。
              不涉及参数取值组合（参数边界由确定性变异线负责）。

物化与执行：
    每 API 一次 LLM 枚举（物化范围：该 API 首个种子 __c0），通过校验的
    变体写为 mutated_codes_<lib>/<api>__c0/func_<i>.py，与参数变异体同
    目录 -> fused_fuzz 的路径扫描/融合执行/四类统计/collect_bugs 全部
    零改动复用。场景与新增调用记录到同目录 func_meta.jsonl 备查
    （.jsonl 不会进入 .py 变体扫描）。

校验管道（每个变体）：
    scenario/co_api 字段齐全 -> ast.parse 可解析 -> 词边界匹配到目标 API
    调用与新增 co_api 调用 -> 长度 <= MAX_LINES -> 按 code 去重
    -> 截断 config.FUNC_MUTATE_MAX。

开关：config.FUNC_MUTATION（默认开，SF_FUNC_MUTATE=0 关闭）。
"""

import ast
import json
import os
import re

import config
import fused_fuzz
from fused_fuzz import touch_progress
from llm_util import chat_json, compact_blobs, restore_blobs
from logger import logger

# ============================================================================
# 2026-11-18 灵活舍弃策略（用户裁定）：超长截断 + 毒化 API 跳过。
# 背景：oneflow 腿 func2 大请求在 one-hub 网关静默挂起（读超时被保活字节
# 重置，永不触发）→ worker 30min 看门狗死亡循环。策略：
#   1) 提示词组件截断（help/seed/max_tokens，可用 SF_FUNC2_* 环境变量调）；
#   2) 线程级硬截止已由 global_config.chat_endpoint 提供（240s 无条件放弃）；
#   3) 同一 API 连续 LLM 全败（None）>= 阈值 → 毒化，本腿后续直接跳过；
#      状态由 sf_worker 持久化到 leg/logs/poisoned_apis.json（跨重启有效）。
# 只毒化"LLM 调用/解析全败"；LLM 成功但变体被校验滤空 = 合法结果，不毒化。
# ============================================================================
_POISON_THRESHOLD = 2
_llm_fail_counts = {}
_poisoned_apis = set()
_API_VOCAB = {}


def set_api_vocab(lib, apis):
    """注入某库的 API 全名词表（来自 extract.jsonl），供非 pt/tf 库校验。"""
    _API_VOCAB[lib] = set(apis)


def is_poisoned(api_name):
    return api_name in _poisoned_apis


def mark_llm_ok(api_name):
    _llm_fail_counts.pop(api_name, None)


def mark_llm_fail(api_name):
    n = _llm_fail_counts.get(api_name, 0) + 1
    _llm_fail_counts[api_name] = n
    if n >= _POISON_THRESHOLD and api_name not in _poisoned_apis:
        _poisoned_apis.add(api_name)
        print(f"[func2] {api_name} 毒化（连续 {n} 次 LLM 失败），本腿跳过",
              flush=True)
    return n


def load_poison(path):
    """worker 启动时加载毒化状态（跨重启续效）。"""
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
        _poisoned_apis.update(st.get("poisoned", []))
        _llm_fail_counts.update(st.get("fails", {}))
        if _poisoned_apis:
            print(f"[func2] 载入毒化 API {len(_poisoned_apis)} 个（跳过）",
                  flush=True)
    except Exception:
        pass


def dump_poison(path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"poisoned": sorted(_poisoned_apis),
                 "fails": {k: v for k, v in _llm_fail_counts.items()
                           if v > 0}},
                f, ensure_ascii=False, indent=1)
    except Exception:
        pass

MAX_LINES = 120          # 单个功能变体代码行数上限（防 prompt 失控产物）

FUNC_SYSTEM = (
    "你是深度学习库模糊测试专家，基于『使用意图 + API 调用序列』对测试"
    "程序做功能变异：把 API 放进不常见但真实的使用场景，并通过新增相互"
    "配合的 API 调用来变换调用序列，探索 API 语义空间、触发文档不会写的"
    "崩溃路径。参数取值保持常规合理，不玩参数值花样。"
)

FUNC_PROMPT = """API: {api}

帮助文档（仅供了解该 API 的核心功能，场景枚举不受文档限制）:
{help}

种子测试代码（现有调用序列的基底，import 风格与目标库参照此处）:
{seed}

任务：从意图与调用序列出发对该 API 做功能变异，枚举至多 {max_n} 个变体。
变异提示分两部分，每个变体必须同时给出：
1) 场景枚举（意图维度）：枚举一个当前 API 不常用的使用场景——真实但
   少见/边缘的用法情境（训练/推理/部署/保存加载/混合精度/分布式等生命
   周期中的非常规位置、模块状态与数据流的非常规组织方式），不涉及参数
   取值组合；
2) 调用序列变换（序列维度）：枚举一个经常和该 API 相互调用的 API，在
   种子调用序列的合适位置（目标 API 调用前/后/之间）新增对它的真实调用，
   并把整段序列组织进上述场景。
即每个变体的功能描述形如"新增 <co_api> 调用，应用于 <scenario> 场景"。

硬性要求：
- 每个变体是完整可独立运行的 python 文件：含必要 import，必须保留对
  目标 API 的真实调用，且必须真实调用 co_api 字段所列的 API；
- 参照种子代码的 import 方式与变量构造风格，不要引入种子中不存在的库；
- 参数值常规合理即可，不要构造参数取值组合（参数边界由另一条确定性
  变异线负责）；
- 不使用精确数值断言（用 shape/dtype/类型/非空等结构与不变量校验）；
- 语法必须合法，不要伪代码、不要占位注释。

只输出 JSON 对象：{{"variants": [{{"name": "简短英文标识", "scenario": "不常用场景一句话", "co_api": "新增调用的API全名", "code": "完整代码"}}]}}"""


def _api_called(code: str, api_name: str) -> bool:
    """词边界检查代码中是否出现了对 API 本体的调用（末段匹配）。"""
    last = (api_name or "").rsplit(".", 1)[-1]
    if not last:
        return False
    return re.search(r"\b%s\s*\(" % re.escape(last), code) is not None


def _validate_variant(code, api_name, co_api=""):
    """校验单个功能变体；给出 co_api 时新增调用也必须真实出现。"""
    if not isinstance(code, str) or not code.strip():
        return False
    if len(code.splitlines()) > MAX_LINES:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    if not _api_called(code, api_name):
        return False
    return not co_api or _api_called(code, co_api)


def enumerate_func_variants(api_name, seed_code, help_msg="",
                            endpoint=None):
    """按"场景枚举 + 调用序列变换"枚举功能变体。

    返回 [{"name", "scenario", "co_api", "code"}, ...]（已校验去重截断）。
    LLM 不可达/解析失败/全部变体无效时返回空列表（调用方记 skipped）。
    """
    endpoint = endpoint or config.FUNC_MUTATE_ENDPOINT
    prompt = FUNC_PROMPT.format(
        api=api_name, help=(help_msg or "")[:4000], seed=seed_code[:6000],
        max_n=config.FUNC_MUTATE_MAX)
    touch_progress()
    data = chat_json(endpoint, FUNC_SYSTEM, prompt, api_name=api_name,
                     step="func_mutate", max_tokens=8192, timeout=240)
    touch_progress()
    raw = (data or {}).get("variants") or []
    out, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        code = item.get("code")
        scenario = str(item.get("scenario") or "").strip()
        co_api = str(item.get("co_api") or "").strip()
        # 策略口径：场景与新增调用缺一不可，且新增调用必须真实出现在代码中
        if not scenario or not co_api:
            continue
        if not _validate_variant(code, api_name, co_api):
            continue
        key = "\n".join(line.rstrip() for line in code.strip().splitlines())
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": str(item.get("name") or f"func_{len(out)}"),
                    "scenario": scenario, "co_api": co_api, "code": code})
        if len(out) >= config.FUNC_MUTATE_MAX:
            break
    if raw and not out:
        logger.warning(f"[func] {api_name}: LLM 返回 {len(raw)} 个变体"
                       f"全部未通过校验")
    return out


def func_mutate_api(api_name, seed_code, output_dir, result_dir,
                    help_msg="", endpoint=None):
    """物化功能变体到 output_dir（func_<i>.py）并提交融合执行。

    变体的场景/新增调用记录到 output_dir/func_meta.jsonl，描述口径为
    "新增 <co_api> 调用，应用于 <scenario> 场景"。
    返回物化数量（0 = 无有效变体，调用方可标记 skipped/done）。
    """
    variants = enumerate_func_variants(api_name, seed_code, help_msg,
                                       endpoint)
    n_written = 0
    meta_lines = []
    for i, v in enumerate(variants):
        path = os.path.join(output_dir, f"func_{i}.py")
        code = v["code"]
        with open(path, "w", encoding="utf-8") as f:
            f.write(code if code.endswith("\n") else code + "\n")
        n_written += 1
        meta_lines.append({"file": f"func_{i}.py", "api": api_name,
                           "name": v["name"], "scenario": v["scenario"],
                           "co_api": v["co_api"],
                           "desc": f"新增{v['co_api']}调用，"
                                   f"应用于{v['scenario']}场景"})
        logger.debug(f"[func] {api_name} 变体 {i}: {v['name']} -> {path}")
    if meta_lines:
        with open(os.path.join(output_dir, "func_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for rec in meta_lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if n_written:
        fused_fuzz.submit_fused(output_dir, result_dir)
    return n_written


# ---------------------------------------------------------------------------
# v2：场景菜单 + S_f 接地 + co_api 真实存在性校验（PT round-2 优化版）
# ---------------------------------------------------------------------------
import importlib  # noqa: E402

_CO_CHECK_CACHE = {}


def co_api_exists(api_name, lib="pytorch"):
    """co_api 必须是库中真实存在的可调用/可构造对象（词表校验，防 LLM 编造）。

    pytorch/tensorflow 走 in-process 导入校验；其它库（如 oneflow）
    2026-11-18 起改用 help/extract 阶段的 API 词表（set_api_vocab 注入，
    sf_worker 在 mutate 阶段从 extract.jsonl 加载）—— 避免在 worker
    进程里 importlib 拉入 oneflow（~170 个 C 线程 + 线程池死锁事故），
    同时修复此前"恒 False"导致 oneflow func2 变体全被滤空、无幂等进度
    可保存的问题。co_api 校验失败只是丢弃该变体，不影响主线。
    """
    if lib not in ("pytorch", "tensorflow"):
        vocab = _API_VOCAB.get(lib)
        if vocab is None:
            return False
        if api_name in vocab:
            return True
        return api_name.lower() in {a.lower() for a in vocab}
    key = (lib, api_name)
    if key in _CO_CHECK_CACHE:
        return _CO_CHECK_CACHE[key]
    ok = False
    try:
        mod = importlib.import_module("torch" if lib == "pytorch" else "tensorflow")
        cur = mod
        parts = api_name.split(".")
        if lib == "pytorch" and parts and parts[0] == "torch":
            parts = parts[1:]
        elif lib == "tensorflow" and parts and parts[0] in ("tf", "tensorflow"):
            parts = parts[1:]
        for p in parts:
            cur = getattr(cur, p)
        ok = True
    except Exception:
        ok = False
    _CO_CHECK_CACHE[key] = ok
    return ok


FUNC_PROMPT_V2 = """API: {api}

帮助文档（了解该 API 的核心功能）:
{help}

种子测试代码（基底，import 风格与变量构造参照此处）:
{seed}

该 API 的已抽取功能场景（S_f，作为场景枚举的接地参考，可超越但不重复）:
{scenarios}

候选共现 API（真实存在，优先从中选取 co_api；确有必要也可用其它真实 API）:
{co_pool}

任务：从意图与调用序列出发对该 API 做功能变异，枚举至多 {max_n} 个变体。
每个变体必须同时给出：
1) 场景枚举（意图维度）：一个不常用但真实的使用场景。优先从以下覆盖缺口
   方向中挑选（按 API 适用性选择，不强制全用）：
   [a] 训练循环：包进 nn.Module + 优化器 SGD/Adam 的 step() 一步；
   [b] autograd：requires_grad 输入 + backward()/autograd.grad；
   [c] 保存/加载：torch.save + torch.load 往返后用加载对象再调用；
   [d] 混合精度：torch.amp.autocast('cpu', dtype=bfloat16) 内调用；
   [e] in-place/out= 形式：与 out-of-place 形式对照调用；
   [f] dtype 转换：输入 .float()/.double()/.half()/.to(torch.int64) 后再调用；
   [g] 广播/组合：与 co_api 组合出链式数据流（如 co_api 输出作为本 API 输入）。
2) 调用序列变换（序列维度）：在种子调用序列前/后/之间新增对 co_api 的真实调用。
功能描述口径："新增 <co_api> 调用，应用于 <scenario> 场景"。

硬性要求：
- 每个变体是完整可独立运行的 python 文件（含必要 import，禁止删除/改写
  种子已有 import；新增 co_api 所需 import 必须完整写全）；
- 必须保留对目标 API 的真实调用，且 co_api 字段所列 API 必须真实出现在
  代码中（co_api 从候选表选，或确保库中真实存在）；
- 对目标 API 与 co_api 的调用各包一层 try/except（捕获 Exception，except
  分支留空 pass）——预期异常是合法覆盖路径，不得让异常中断后续语句；
- 不使用精确数值断言（shape/dtype/类型/非空等结构性校验，或无断言）；
- 参数值常规合理，语法合法，无伪代码、无占位注释；
- 变体之间调用结构必须不同（不同场景或不同 co_api 或不同数据流位置）。

只输出 JSON 对象：{{"variants": [{{"name": "简短英文标识", "scenario": "一句话场景", "co_api": "新增调用的API全名", "code": "完整代码"}}]}}"""


def func_mutate_api_v2(api_name, seed_code, output_dir, result_dir,
                       help_msg="", scenarios=None, co_pool=None,
                       endpoint=None, lib="pytorch"):
    """v2 功能变异：S_f 接地 + 场景菜单 + co_api 真实存在性校验。

    scenarios: [scenario 字符串列表]（来自 extract/decompose 的 S_f）；
    co_pool:   [API 全名列表]（已按库过滤真实存在者）。
    物化 func2_<i>.py（与 func_* 区分），幂等。
    """
    if os.path.isdir(output_dir) and any(
            fn.startswith("z9_func2_") and fn.endswith(".py")
            for fn in os.listdir(output_dir)):
        return 0
    tail = re.escape(api_name.split(".")[-1])
    if not re.search(r"\b" + tail + r"\s*\(", seed_code):
        return 0
    sc = scenarios or []
    sc_text = "\n".join(f"- {s}" for s in sc[:8]) or "（无）"
    cp_text = "\n".join(f"- {c}" for c in (co_pool or [])[:30]) or "（无）"
    prompt = FUNC_PROMPT_V2.format(
        api=api_name, help=(help_msg or "")[:4000], seed=seed_code[:6000],
        scenarios=sc_text, co_pool=cp_text,
        max_n=config.FUNC_MUTATE_MAX)
    touch_progress()
    data = chat_json(endpoint or config.FUNC_MUTATE_ENDPOINT, FUNC_SYSTEM,
                     prompt, api_name=api_name, step="func_mutate",
                     max_tokens=8192, timeout=240)
    touch_progress()
    raw = (data or {}).get("variants") or []
    out, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        code = item.get("code")
        scenario = str(item.get("scenario") or "").strip()
        co_api = str(item.get("co_api") or "").strip()
        if not scenario:
            continue
        if co_api and not co_api_exists(co_api, lib):
            continue
        if not _validate_variant(code, api_name, co_api if co_api else ""):
            continue
        key = "\n".join(l.rstrip() for l in code.strip().splitlines())
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": str(item.get("name") or f"z9_func2_{len(out)}"),
                    "scenario": scenario, "co_api": co_api, "code": code})
        if len(out) >= config.FUNC_MUTATE_MAX:
            break
    n_written = 0
    meta_lines = []
    for i, v in enumerate(out):
        path = os.path.join(output_dir, f"z9_func2_{i}.py")
        code = v["code"]
        with open(path, "w", encoding="utf-8") as f:
            f.write(code if code.endswith("\n") else code + "\n")
        n_written += 1
        meta_lines.append({"file": f"z9_func2_{i}.py", "api": api_name,
                           "name": v["name"], "scenario": v["scenario"],
                           "co_api": v["co_api"],
                           "desc": f"新增{v['co_api']}调用，应用于{v['scenario']}场景"})
    if meta_lines:
        with open(os.path.join(output_dir, "z9_func2_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for rec in meta_lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if n_written:
        fused_fuzz.submit_fused(output_dir, result_dir)
    return n_written

# ---------------------------------------------------------------------------
# v3：扩展语义方向菜单（PT round-3）——在 v2 的 7 方向基础上增加
#     [h] 差分等价 / [i] 代数律 / [j] 不变量 / [k] 组合链 / [l] 符号图
#     五个方向，并强化不变量校验措辞（参考 TFuzz 不变量生成、CrossFuzz
#     差分等价、Fuzz4All 语义变异的思路）。物化 func2_<i>.py，幂等。
# ---------------------------------------------------------------------------
FUNC_PROMPT_V3 = """API: {api}

帮助文档（了解该 API 的核心功能）:
{help}

种子测试代码（基底，import 风格与变量构造参照此处）:
{seed}

该 API 的已抽取功能场景（S_f，作为场景枚举的接地参考，可超越但不重复）:
{scenarios}

候选共现 API（真实存在，优先从中选取 co_api；确有必要也可用其它真实 API）:
{co_pool}

任务：从意图与调用序列出发对该 API 做功能变异，枚举至多 {max_n} 个变体。
每个变体必须同时给出：
1) 场景枚举（意图维度）：一个不常用但真实的使用场景。优先从以下 14 个覆盖
   缺口方向中挑选（按 API 适用性选择 2-3 个主方向，不强制全用）：
   [a] 训练循环：包进 nn.Module + 优化器 SGD/Adam 的 step() 一步；
   [b] autograd：requires_grad 输入 + backward()/autograd.grad；
   [c] 保存/加载：torch.save + torch.load 往返后用加载对象再调用；
   [d] 混合精度：torch.amp.autocast('cpu', dtype=bfloat16) 内调用；
   [e] in-place/out= 形式：与 out-of-place 形式对照调用；
   [f] dtype 转换：输入 .float()/.double()/.half()/.to(torch.int64) 后再调用；
   [g] 广播/组合：与 co_api 组合出链式数据流（如 co_api 输出作为本 API 输入）；
   [h] 差分等价：构造两个语义等价但实现路径不同的调用（如 x*1 与 x、
       torch.sum(x, dim) 与 reshape+索引、out= 与返回值、float 与 double
       输入），比较二者 shape/结构是否一致（允许数值容差，用 allclose 或
       仅比较 shape/dtype）；
   [i] 代数律：构造满足结合律/交换律/分配律/逆元律的输入组合
       （如 (A@B)@C vs A@(B@C)、x+y vs y+x、x*(y+z) vs x*y+x*z、
       x-x==0、x@I==x），在 try/except 中验证或仅执行以覆盖路径；
   [j] 不变量：调用后检查结构不变量——shape 公式（输出维度与输入维度的
       代数关系）、dtype 保持、对称性（如 Gram 矩阵半正定：G@G 的符号）、
       正定性、单调性（如 softmax 输出和为 1）、边界值（如 clamp 不越界）；
   [k] 组合链：把目标 API 嵌入 3-5 个算子的真实流水线
       （normalize→conv→activation→pool 或 norm→scale→shift 等），
       每步都用真实张量，覆盖多算子连续调用的数据流；
   [l] 符号图：把包含目标 API 的函数用 torch.fx.symbolic_trace 跟踪为
       图，再 forward 一次（覆盖 fx IR 构建 + 图执行两条路径）。
2) 调用序列变换（序列维度）：在种子调用序列前/后/之间新增对 co_api 的真实调用。
功能描述口径："新增 <co_api> 调用，应用于 <scenario> 场景（方向 [x]）"。

硬性要求：
- 每个变体是完整可独立运行的 python 文件（含必要 import，禁止删除/改写
  种子已有 import；新增 co_api 所需 import 必须完整写全）；
- 必须保留对目标 API 的真实调用，且 co_api 字段所列 API 必须真实出现在
  代码中（co_api 从候选表选，或确保库中真实存在）；
- 对目标 API 与 co_api 的调用各包一层 try/except（捕获 Exception，except
  分支留空 pass）——预期异常是合法覆盖路径，不得让异常中断后续语句；
- 差分/不变量校验只允许结构性（shape/dtype/类型/非空/allclose 容差
  1e-4）或 try/except 内的软检查，禁止会让程序 crash 的硬 assert；
- 参数值常规合理，语法合法，无伪代码、无占位注释；
- 变体之间调用结构必须不同（不同方向或不同 co_api 或不同数据流位置），
  且尽量覆盖不同的方向编号（不要 8 个变体都用 [a]）。

只输出 JSON 对象：{{"variants": [{{"name": "简短英文标识", "scenario": "一句话场景+方向编号", "co_api": "新增调用的API全名", "code": "完整代码"}}]}}"""

# ---------------------------------------------------------------------------
# v3 TF 版（round-4 TF 腿）：14 方向菜单的 TensorFlow 2.x 原生实现
# ---------------------------------------------------------------------------
FUNC_PROMPT_V3_TF = """API: {api}

帮助文档（了解该 API 的核心功能）:
{help}

种子测试代码（基底，import 风格与变量构造参照此处）:
{seed}

该 API 的已抽取功能场景（S_f，作为场景枚举的接地参考，可超越但不重复）:
{scenarios}

候选共现 API（真实存在，优先从中选取 co_api；确有必要也可用其它真实 API）:
{co_pool}

任务：从意图与调用序列出发对该 API 做功能变异，枚举至多 {max_n} 个变体。
每个变体必须同时给出：
1) 场景枚举（意图维度）：一个不常用但真实的使用场景。优先从以下 14 个覆盖
   缺口方向中挑选（按 API 适用性选择 2-3 个主方向，不强制全用）：
   [a] 训练循环：tf.Variable 可训练参数 + tf.keras.optimizers.Adam 的
       apply_gradients 一步训练步；
   [b] 梯度：with tf.GradientTape() 包住目标 API 调用，tape.gradient 取梯度；
   [c] 保存/加载：tf.train.Checkpoint 或 tf.saved_model 的 save/load 往返后
       用加载的对象再调用；
   [d] 混合精度：tf.keras.mixed_precision.set_global_policy('mixed_float16'
       或 'mixed_bfloat16') 后再调用；
   [e] in-place：tf.Variable.assign / tf.raw_ops.AssignAdd 等原地更新形式，
       与 out-of-place 形式对照调用；
   [f] dtype 转换：tf.cast 到 float64/float16/int32 后再调用；
   [g] 广播/组合：与 co_api 组合出链式数据流（tf.broadcast_to/tf.concat，
       如 co_api 输出作为本 API 输入）；
   [h] 差分等价：构造两个语义等价但实现路径不同的调用（如 eager 与
       tf.function 包裹、float32 与 float64 输入、tf.matmul(x, I) 与 x），
       比较二者 shape/结构是否一致（允许数值容差，用 allclose 或仅比较
       shape/dtype）；
   [i] 代数律：构造满足结合律/交换律/分配律/逆元律的输入组合
       （如 (A@B)@C vs A@(B@C)、x+y vs y+x、x*(y+z) vs x*y+x*z、
       x-x==0、x@I==x），在 try/except 中验证或仅执行以覆盖路径；
   [j] 不变量：调用后检查结构不变量——shape 公式（输出维度与输入维度的
       代数关系）、dtype 保持、对称性（如 Gram 矩阵半正定：G@G 的符号）、
       正定性、单调性（如 softmax 输出和为 1）、边界值（如 clip 不越界）；
   [k] 组合链：把目标 API 嵌入 3-5 个算子的真实流水线
       （tf.nn 的 normalize→conv→activation→pool 或 norm→scale→shift 等），
       每步都用真实张量，覆盖多算子连续调用的数据流；
   [l] 符号图：把包含目标 API 的函数用 tf.function 包装后
       get_concrete_function 调用一次（覆盖 graph mode 图构建 + 图执行
       两条路径），或 tf.function(jit_compile=True) 走 XLA 路径。
2) 调用序列变换（序列维度）：在种子调用序列前/后/之间新增对 co_api 的真实调用。
功能描述口径："新增 <co_api> 调用，应用于 <scenario> 场景（方向 [x]）"。

硬性要求：
- 每个变体是完整可独立运行的 python 文件（含必要 import，禁止删除/改写
  种子已有 import；新增 co_api 所需 import 必须完整写全）；
- 必须保留对目标 API 的真实调用，且 co_api 字段所列 API 必须真实出现在
  代码中（co_api 从候选表选，或确保库中真实存在）；
- 对目标 API 与 co_api 的调用各包一层 try/except（捕获 Exception，except
  分支留空 pass）——预期异常是合法覆盖路径，不得让异常中断后续语句；
- 差分/不变量校验只允许结构性（shape/dtype/类型/非空/allclose 容差
  1e-4）或 try/except 内的软检查，禁止会让程序 crash 的硬 assert；
- 参数值常规合理，语法合法，无伪代码、无占位注释；
- 变体之间调用结构必须不同（不同方向或不同 co_api 或不同数据流位置），
  且尽量覆盖不同的方向编号（不要 8 个变体都用 [a]）。

只输出 JSON 对象：{{"variants": [{{"name": "简短英文标识", "scenario": "一句话场景+方向编号", "co_api": "新增调用的API全名", "code": "完整代码"}}]}}"""


def func_mutate_api_v3(api_name, seed_code, output_dir, result_dir,
                       help_msg="", scenarios=None, co_pool=None,
                       endpoint=None, lib="pytorch"):
    """v3 功能变异：v2 + 扩展语义方向菜单（[h]-[l] 差分等价/代数律/不变量/
    组合链/符号图）。物化 func2_<i>.py，幂等（与 v2 同前缀，互斥替换）。"""
    if os.path.isdir(output_dir) and any(
            fn.startswith("z9_func2_") and fn.endswith(".py")
            for fn in os.listdir(output_dir)):
        return 0
    if is_poisoned(api_name):
        return 0
    tail = re.escape(api_name.split(".")[-1])
    if not re.search(r"\b" + tail + r"\s*\(", seed_code):
        return 0
    sc = scenarios or []
    sc_text = "\n".join(f"- {s}" for s in sc[:8]) or "（无）"
    cp_text = "\n".join(f"- {c}" for c in (co_pool or [])[:30]) or "（无）"
    _tpl = FUNC_PROMPT_V3_TF if lib == "tensorflow" else FUNC_PROMPT_V3
    # 2026-11-18 超长截断（用户裁定）：提示词/输出上限收紧，缩短单次生成
    # 时延，降低网关挂起概率；可用 SF_FUNC2_* 环境变量覆盖。
    _hm = int(os.environ.get("SF_FUNC2_HELP_MAX", "1600"))
    _sm = int(os.environ.get("SF_FUNC2_SEED_MAX", "2800"))
    _mt = int(os.environ.get("SF_FUNC2_MAXTOK", "6000"))
    _to = int(os.environ.get("SF_FUNC2_TIMEOUT", "240"))
    # 长 base64 字面量先压哨兵（同 mirror；防 LLM 复述损坏 4KB 数据）
    seed_c, blobs = compact_blobs(seed_code)
    prompt = _tpl.format(
        api=api_name, help=(help_msg or "")[:_hm], seed=seed_c[:_sm],
        scenarios=sc_text, co_pool=cp_text,
        max_n=config.FUNC_MUTATE_MAX)
    touch_progress()
    # retries=1（2026-11-18）：失败重试减半——毒化机制接管"放弃"决策，
    # 避免单个毒化 API 在 3×240s 上耗死整个 30 分钟窗口。
    data = chat_json(endpoint or config.FUNC_MUTATE_ENDPOINT, FUNC_SYSTEM,
                     prompt, api_name=api_name, step="func_mutate",
                     max_tokens=_mt, timeout=_to, retries=1)
    touch_progress()
    if data is None:
        mark_llm_fail(api_name)
        return 0
    mark_llm_ok(api_name)
    raw = data.get("variants") or []
    out, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        code = item.get("code")
        if isinstance(code, str):
            code = restore_blobs(code, blobs)
        scenario = str(item.get("scenario") or "").strip()
        co_api = str(item.get("co_api") or "").strip()
        if not scenario:
            continue
        if co_api and not co_api_exists(co_api, lib):
            continue
        if not _validate_variant(code, api_name, co_api if co_api else ""):
            continue
        key = "\n".join(l.rstrip() for l in code.strip().splitlines())
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": str(item.get("name") or f"z9_func2_{len(out)}"),
                    "scenario": scenario, "co_api": co_api, "code": code})
        if len(out) >= config.FUNC_MUTATE_MAX:
            break
    n_written = 0
    meta_lines = []
    for i, v in enumerate(out):
        path = os.path.join(output_dir, f"z9_func2_{i}.py")
        code = v["code"]
        with open(path, "w", encoding="utf-8") as f:
            f.write(code if code.endswith("\n") else code + "\n")
        n_written += 1
        meta_lines.append({"file": f"z9_func2_{i}.py", "api": api_name,
                           "name": v["name"], "scenario": v["scenario"],
                           "co_api": v["co_api"],
                           "desc": f"新增{v['co_api']}调用，应用于{v['scenario']}场景"})
    if meta_lines:
        with open(os.path.join(output_dir, "z9_func2_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for rec in meta_lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if n_written:
        fused_fuzz.submit_fused(output_dir, result_dir)
    return n_written
