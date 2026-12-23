"""SF-Random 消融变体：用随机取值替换语义边界取值（论文 RQ4）。

与 SF（完整语义变异）的唯一区别：
  * 变异点仍由 ApiCallTransformer 从（分解重组生成的）种子中收集——与 SF 相同；
  * 每个变异点的取值改为按参数类型均匀随机采样，不再使用
    2**63-1 / 0 / -1 / -36028797018963968 等语义边界值；
  * 关闭 mirror / fctx / func2 等 LLM 语义变异维度，只保留 AST 随机取值注入
    （由 sf_worker.stage_mutate_random 通过环境变量 + monkey-patch 实现）。

用途：隔离"语义变异策略"对覆盖率的贡献（SF vs SF-Random）。
取值确定性：每个变异点的 RNG 由该点内容（api+位置+原值+类型）的 md5 派生，
与线程调度顺序无关，重复运行可复现。
"""

import copy
import hashlib
import random

_ALPHA = "abcdefghijklmnopqrstuvwxyz0123456789"


def _point_rng(mutation_point):
    """按变异点内容派生确定性 RNG（跨运行、跨线程顺序可复现）。"""
    key = "|".join([
        str(mutation_point.get("api_name", "")),
        str(mutation_point.get("src_index", "")),
        str(mutation_point.get("src"))[:160],
        str(mutation_point.get("src_type")),
    ])
    seed = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:8],
                          "big")
    return random.Random(seed)


def _rand_values(r, src_type):
    """按参数类型返回一组随机取值（数量与语义算法同量级，保证预算可比）。"""
    st = str(src_type)
    if "bool" in st:
        a = r.choice([True, False])
        return [a, not a]
    if "int" in st:
        return [
            r.randint(-(2 ** 31), 2 ** 31 - 1),
            r.randint(-10 ** 9, 10 ** 9),
            r.randint(-100, 100),
            r.choice([0, 1, -1]),
        ]
    if "float" in st:
        return [
            r.uniform(-1e9, 1e9),
            r.uniform(-1e-6, 1e-6),
            r.choice([0.0, 1.0, -1.0]),
        ]
    if "str" in st:
        return [
            "".join(r.choices(_ALPHA, k=r.randint(1, 16))),
            "",
            str(r.randint(-1000, 1000)),
        ]
    if "list" in st:
        L = r.randint(0, 6)
        return [[r.randint(-10 ** 6, 10 ** 6) for _ in range(L)], []]
    if "dict" in st:
        return [{}]
    if "tuple" in st:
        return [tuple(r.randint(-10 ** 6, 10 ** 6)
                      for _ in range(r.randint(1, 4)))]
    return []


def random_mutate_data(mutation_point):
    """与 mutation_manager.mutate_data 同签名：返回随机取值的变异点列表。

    保持与 SF 相同的"无有意义变异类型跳过"（get_mutation_algorithm 为 None）
    和参数守卫（filter_targs，无信息时放行）行为，只把取值来源从语义边界
    换成随机采样。
    """
    try:
        src = mutation_point.get("src")
        src_type = str(mutation_point.get("src_type"))
        targ_type = str(mutation_point.get("targ_type"))
        # 与 SF 一致：该类型无有意义变异（NoneType 等）则跳过该点。
        from mutation_manager import get_mutation_algorithm
        if get_mutation_algorithm(src_type, targ_type) is None:
            return []
        r = _point_rng(mutation_point)
        targs = _rand_values(r, src_type)
        # 参数守卫：过滤必然类型不符/值域违规的取值（上游预防，无信息时放行）。
        try:
            import param_guard
            targs = param_guard.filter_targs(mutation_point, targs)
        except Exception:
            pass
        if not targs:
            return []
        out = []
        for v in targs:
            mp = copy.deepcopy(mutation_point)
            mp["targ"] = v
            mp["is_mutate"] = True
            out.append(mp)
        return out
    except Exception:
        return []
