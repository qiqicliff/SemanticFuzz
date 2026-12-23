"""
测试代码生成：参数划分 jsonl -> 每个组合一段可执行测试代码。

沿用 partition_fuzz 的提示词与断点续跑模式：
    - 每条参数划分（含 api_interaction / 参数类型取值 / 语法约束）生成一段
      核心测试代码；
    - 代码落到 SEED_CODE_DIR/<api>/<api>_<idx>.py（fuzz 阶段的种子目录）；
    - status json 记录每个 API 已生成的划分索引，支持续跑。
"""

import json
import logging
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from global_config import chat_endpoint
from llm_util import strip_code_fences
from partition import load_partitions

log = logging.getLogger("sf.generate")

RESULT_DIR = config.SEED_CODE_DIR
STATUS_FILE = os.path.join(RESULT_DIR, "fuzz_status.json")

# ---------------------------------------------------------------------------
# 语义级去重 + 多样性再生（SF 语义机制去重层）
#
# 实测：同一 API 目录内约 16% 的种子与已有种子同构（AST 结构与常量完全相同，
# 典型：旧版单变体 X_0.py 与新版 v0 X_0_v0.py 逐字节相同）。同构种子零边际
# 覆盖却消耗整份变异+执行预算。
#
# 策略：生成代码与已生成骨架撞车时，不保存重复，而是带"多样性指令"
# （温度调高 + 明确要求不同调用结构）最多再生 SF_SEED_DEDUP_RETRY 次，
# 把该槽位转化为新的唯一程序；仍撞车则兜底保存，保证推进不卡死。
# SF_SEED_DEDUP=0 关闭（保持旧行为）。
# ---------------------------------------------------------------------------
_DEDUP_ON = os.environ.get("SF_SEED_DEDUP", "1") != "0"
_DIV_TEMP = float(os.environ.get("SF_SEED_DIV_TEMP", "0.7"))
_DIV_RETRY = int(os.environ.get("SF_SEED_DEDUP_RETRY", "2"))
_HINT_MAX = 1200


def skeleton(code: str):
    """规范化 AST 键（委托 semantic_dedup.ast_key；不可解析返回 None）。"""
    from semantic_dedup import ast_key
    return ast_key(code)


def _load_api_skeletons(api_name: str) -> dict:
    """同 API 目录已有种子：{skeleton: filename}（断点续跑安全，含旧版文件）。"""
    seen = {}
    d = os.path.join(RESULT_DIR, api_name)
    if not os.path.isdir(d):
        return seen
    for fn in os.listdir(d):
        if not fn.endswith(".py"):
            continue
        try:
            code = open(os.path.join(d, fn), encoding="utf-8",
                        errors="replace").read()
        except Exception:
            continue
        sk = skeleton(code)
        if sk is not None:
            seen[sk] = fn
    return seen


_VARIANT_EMPHASIS = {
    0: "生成核心语义调用：按 API 的标准用法构造输入并调用目标 API，"
       "覆盖其主要执行路径。",
    1: "生成边界取值调用：在核心调用的基础上，为参数注入边界/极端取值"
       "（如 0、-1、空形状、极大/极小值、特殊浮点），触发边界路径。",
    2: "生成功能交互调用：把目标 API 放进真实的组合场景（与其他相关 API "
       "协同、训练/推理/序列化等生命周期位置），触发交互路径。",
}


def gen_prompt(api_name, init_code, param_partition, api_constraint,
               variant: int = 0, direct_mode: bool = False):
    """代码生成提示词（与 partition_fuzz 一致 + 断言策略）。

    variant 0/1/2 分别强调核心语义 / 边界取值 / 功能交互，为同一参数
    分区产出多样化调用，放大 SF 语义分解重组的多样性收益。

    direct_mode（SF-Direct 消融）：去掉"重组后语义单元"信息——参数类型
    与功能交互两槽恒为空（与 SF 空组合输出逐字节相同），其余
    （init_code/语法约束/生成重点/强制要求/断言策略/字面量策略）不变。
    """
    dtype_info = {} if direct_mode else \
        {k: v for k, v in param_partition.items() if k != "api_interaction"}
    focus = _VARIANT_EMPHASIS.get(variant, _VARIANT_EMPHASIS[0])
    import ablate
    _drop = ablate.ablate_units()
    if "p" in _drop:
        dtype_info = {}
    _interaction = "" if direct_mode else \
        (param_partition.get("api_interaction", "") or "")
    if "f" in _drop:
        _interaction = ""
    _constraint = api_constraint or ""
    if "c" in _drop:
        _constraint = ""
    return f"""为{api_name}生成一段完整、可执行的Python测试程序。可参考下面的初始代码片段，但不要局限于它的规模：按目标 API 的标准用法构造真实输入，调用目标 API 并覆盖其主要执行路径，可结合相关 API 构成真实使用场景（数值计算/训练/推理等）：

{init_code}

本次生成重点：{focus}

要求：
1. 参数类型：{dtype_info}
2. 功能交互：{_interaction}
3. 语法约束：{_constraint}

强制要求：
1. 只输出可执行的Python代码片段，禁止任何解释、注释、markdown标记
2. 代码必须简洁，只包含核心测试逻辑
3. 确保语法正确，可直接运行
4. 不要输出任何非代码内容
5. {config.PROMPT_CODE_POLICY}"""


def llm_generate_code(api_name, init_code, param_partition, api_constraint,
                      endpoint=None, retries: int = 2, variant: int = 0,
                      temperature: float = 0.0, diversity_hint: str = None,
                      direct_mode: bool = False):
    """生成单个组合的测试代码（失败重试，仍失败返回空串）。

    diversity_hint 非空时为多样性再生模式：注入已存在的同构代码并要求
    生成与之调用结构不同的代码（配合 temperature>0 打破确定性收敛）。
    direct_mode 见 gen_prompt。
    """
    prompt = gen_prompt(api_name, init_code, param_partition, api_constraint,
                        variant=variant, direct_mode=direct_mode)
    if diversity_hint:
        prompt += (
            "\n\n【多样性强制要求】以下代码已在该 API 生成过：\n"
            + diversity_hint +
            "\n你必须生成与上述调用结构不同的代码：更换输入构造方式、张量"
            "形状/dtype 组合，或引入其他相关 API 协同；禁止输出与上述相同"
            "或仅常量取值不同的代码。")
    endpoint = endpoint or config.GEN_ENDPOINT
    for attempt in range(retries + 1):
        # temperature=0：论文口径 "Set the LLM temperature to 0 to eliminate
        # randomness"，保证实验可复现；多样性再生路径允许 temperature>0
        res = chat_endpoint(endpoint, [{"role": "user", "content": prompt}],
                            step="gen", temperature=temperature)
        if res.strip():
            return strip_code_fences(res)
        time.sleep(1)
    return ""


def save_code(code, api_name, idx):
    """保存代码文件，返回路径。"""
    code_dir = os.path.join(RESULT_DIR, api_name)
    os.makedirs(code_dir, exist_ok=True)
    filepath = os.path.join(code_dir, f"{api_name.replace('.', '_')}_{idx}.py")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(code)
    return filepath


def load_status():
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


_STATUS_LOCK = threading.Lock()


def save_status(status):
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    # 每线程唯一 tmp + 全局锁：多 worker 并发写入不再竞争同一 .tmp 名
    #（原实现 16 线程共用 fuzz_status.json.tmp，并发 os.replace 互相删除
    #  → [Errno 2] No such file）。锁只护 replace，写入仍并行。
    tmp = f"{STATUS_FILE}.tmp.{os.getpid()}.{threading.get_ident()}"
    # 竞态修复（无锁争用）：快照在 _STATUS_LOCK 内（短暂迭代，与写入互斥，
    # 防 "dictionary changed size during iteration"）；json.dump 在锁外
    # （慢但不持锁）→ 不把 25+ 线程的 save 串行化（实测锁内序列化掉速 70%）。
    with _STATUS_LOCK:
        snapshot = {k: {"generated": list(v["generated"])}
                    for k, v in status.items()}
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    with _STATUS_LOCK:
        try:
            os.replace(tmp, STATUS_FILE)
        except FileNotFoundError:
            pass


def process_api(partitions: dict, status: dict, workers: int = 5,
                endpoint=None):
    """处理单个 API 的全部未生成组合。"""
    api_name = partitions["api_name"]
    api_constraint = partitions.get("constraints", "")
    init_code = partitions.get("init_code", "")
    parts = partitions.get("param_partitions") or []
    total = len(parts)

    # 已完成集合：以磁盘文件为准（状态键只作补充），根治旧版 int 键
    # 与新版 "iv0" 字符串键混用导致 sorted() TypeError 的反复重生成
    processed = set()
    _d = os.path.join(RESULT_DIR, api_name)
    if os.path.isdir(_d):
        _pre = re.escape(api_name.replace('.', '_')) + r'_'
        for _fn in os.listdir(_d):
            _m = re.fullmatch(_pre + r'(\d+)(?:_v(\d+))?\.py', _fn)
            if _m:
                processed.add(f"{_m.group(1)}v{_m.group(2) or 0}")
    for _k in status.get(api_name, {}).get("generated", []):
        processed.add(_k if isinstance(_k, str) else f"{int(_k)}v0")
    # 多版本种子：同一参数分区生成 SF_GEN_VARIANTS 个提示变体
    #（0=核心语义 / 1=边界取值 / 2=功能交互），放大语义重组多样性
    n_var = max(1, int(os.environ.get("SF_GEN_VARIANTS") or 3))
    to_generate = []
    for i, p in enumerate(parts):
        for v in range(n_var):
            key = f"{i}v{v}"
            if key not in processed:
                to_generate.append((i, v, p))

    if not to_generate:
        log.info("[%s] 全部完成，跳过", api_name)
        return 0

    log.info("[%s] 开始生成 %d/%d 个代码（每分区 %d 变体）", api_name,
             len(to_generate), total * n_var, n_var)
    api_start = time.time()
    completed = 0

    # 同目录骨架注册表（断点续跑安全：先载入磁盘上已有种子）
    _skel_map = _load_api_skeletons(api_name)
    _skel_lock = threading.Lock()
    _diversity_regen = [0]

    def _try_save_with_diversity(idx, v, code, p):
        """语义去重：与同目录已有种子同构时，带多样性指令再生，
        把该槽位转化为新的唯一程序；仍撞车/不可解析则兜底保存原码。
        返回 (最终代码, 最终骨架或 None)。"""
        if not _DEDUP_ON:
            return code, None
        sk = skeleton(code)
        if sk is None:
            return code, None               # 不可解析：不参与去重，照常保存
        with _skel_lock:
            dup = sk in _skel_map
        if not dup:
            return code, None
        _diversity_regen[0] += 1
        hint = ""
        try:
            with _skel_lock:
                _fn = _skel_map.get(sk)
            if _fn:
                hint = open(os.path.join(RESULT_DIR, api_name, _fn),
                            encoding="utf-8", errors="replace").read()[-_HINT_MAX:]
        except Exception:
            pass
        for _r in range(_DIV_RETRY):
            code2 = llm_generate_code(api_name, init_code, p, api_constraint,
                                      endpoint, 2, v, temperature=_DIV_TEMP,
                                      diversity_hint=hint)
            if not code2.strip():
                break
            code = code2
            sk = skeleton(code)
            if sk is None:
                break
            with _skel_lock:
                if sk not in _skel_map:
                    break
        return code, sk

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(llm_generate_code, api_name, init_code, p,
                                   api_constraint, endpoint, 2, v): (i, v, p)
                   for i, v, p in to_generate}

        for future in as_completed(futures):
            idx, v, p = futures[future]
            try:
                code = future.result()
                if not code.strip():
                    log.warning("[%s] 索引%d/v%d 生成结果为空", api_name, idx, v)
                    continue
                code, sk = _try_save_with_diversity(idx, v, code, p)
                save_code(code, api_name, f"{idx}_v{v}")
                if sk is not None:
                    with _skel_lock:
                        _skel_map[sk] = f"{api_name.replace('.', '_')}_{idx}_v{v}.py"
                processed.add(f"{idx}v{v}")
                completed += 1

                # 写入共享 status 与 save_status 的 json.dump 互斥（同 _STATUS_LOCK），
                # 高并发下防止 "dictionary changed size during iteration"。
                with _STATUS_LOCK:
                    status[api_name] = {"generated": sorted(processed)}
                save_status(status)
            except Exception as e:
                log.error("[%s] 索引%d/v%d 失败: %s", api_name, idx, v, e)

    if _DEDUP_ON:
        log.info("[%s] 完成! 生成%d个，其中多样性再生触发 %d 次，耗时 %.1fs",
                 api_name, completed, _diversity_regen[0],
                 time.time() - api_start)
    else:
        log.info("[%s] 完成! 生成%d个，耗时 %.1fs", api_name, completed,
                 time.time() - api_start)
    return completed


def generate_all(lib: str, max_workers: int = None, endpoint=None) -> str:
    """
    对一个库的参数划分批量生成测试代码。返回种子代码目录。
    """
    partitions_list = load_partitions(lib)
    # 执行级毒化 API 跳过（2026-11-19）：反复僵死/超时/OOM 的 API 其全部
    # combo 不生成种子（省 LLM），与执行侧 _exec_poison 同一份清单。
    _epf = os.environ.get("SF_EXEC_POISON_FILE")
    if _epf and os.path.exists(_epf):
        try:
            _poi = {re.sub(r"__c\d+$", "", x) for x in json.load(open(_epf))}
            _before = len(partitions_list)
            partitions_list = [p for p in partitions_list
                                if p.get("api_name", "").replace(".", "_")
                                not in _poi]
            log.info("[poison] 毒化跳过 %d/%d 个 API（不生成 combo）",
                     _before - len(partitions_list), _before)
        except Exception:
            pass
    os.makedirs(RESULT_DIR, exist_ok=True)
    status = load_status()
    log.info("[%s] 共 %d 个API，开始生成测试代码...", lib, len(partitions_list))
    main_start = time.time()

    workers = max_workers or config.MAX_WORKERS
    total_codes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers // 2 or 1)) as executor:
        futures = {executor.submit(process_api, p, status, 5, endpoint): p
                   for p in partitions_list}
        for future in as_completed(futures):
            try:
                total_codes += future.result()
            except Exception as e:
                log.error("API处理失败: %s", e)

    log.info("[COMPLETE] 全部完成! 共生成 %d 段代码，耗时 %.1fs -> %s",
             total_codes, time.time() - main_start, RESULT_DIR)
    return RESULT_DIR


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lib = sys.argv[1] if len(sys.argv) > 1 else "pytorch"
    generate_all(lib)
