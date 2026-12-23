"""
Step 4: 全组合重组 -> C_full（含去重）。

全组合空间是 5 类语义单元取值空间的笛卡尔积：

    C_full = V_d x V_c x V_p x V_f x V_e

计算乘积前先去重：
    - 每个参数的取值列表去重（精确匹配、保序）
    - functionality 场景按 `scenario` 去重
    - 代码示例按 `code` 去重

基数（不可划分且缺席的单元贡献 1 个"空"取值，不会把乘积归零）：
    |V_d| = 1                 （definition，恒一个取值）
    |V_c| = 1                 （语法约束，不可划分的 0-1 取值）
    |V_p| = prod_i |values(param_i)|   （去重后的参数取值空间）
    |V_f| = max(1, #去重后 functionality)
    |V_e| = max(1, #去重后 example)

与 evaluate/unit/step4_recombine.py 严格一致（全组合，非 pairwise）。
"""

import json
import re

import config


def _list_size(vals):
    """取值空间大小，遵循'空 -> 1 个空取值'约定。"""
    if vals is None:
        return 1
    if isinstance(vals, (list, tuple)):
        return len(vals) if len(vals) > 0 else 1
    return 1


def _key(v):
    """可哈希去重键（兼容偶尔出现的嵌套 list/dict 取值）。"""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    return v


def _dedup(vals):
    """按可哈希键去重，保序。"""
    if not isinstance(vals, list):
        return vals
    seen = set()
    out = []
    for v in vals:
        k = _key(v)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


_BOOL_VALUES = {"bool", "bool:True", "bool:False", "True", "False"}


def _canonical_type(v):
    """小写化并去掉泛型参数：'tuple[int]'/'Tuple[int]'/'tuple of ints' -> 'tuple'。

    数字保留，dtype 名不受影响：'int64' -> 'int64' 而非 'int'。"""
    s = str(v).lower().strip()
    m = re.match(r"^[a-z0-9]+", s)
    return m.group(0) if m else s


def _normalize_values(vals):
    """
    将参数取值列表规范化为最严格的文档口径：
      1. 去重
      2. 去掉 "None"（optional 不是语义取值）
      3. 折叠 bool 变体（bool:True/bool:False -> "bool"）
      4. 合并同一角色的拼写别名 —— 仅对裸类型名（无 ':' 子类，
         因此 'str:rgb' 这类文档枚举与 float32 等 dtype 不受影响）：
           int/tuple/list -> "int";  string/callable/str -> "string"
    """
    if not isinstance(vals, list):
        return [vals] if vals is not None else ["默认"]
    vals = _dedup(vals)
    vals = [v for v in vals if v != "None"]
    if not vals:
        return ["默认"]

    if any(isinstance(v, str) and v in _BOOL_VALUES for v in vals):
        others = [v for v in vals if not (isinstance(v, str) and v in _BOOL_VALUES)]
        vals = ["bool"] + others

    # 仅当所有取值都是裸类型名（无 ':'）时合并拼写别名
    if all(isinstance(v, str) and ":" not in v for v in vals):
        canonical = [_canonical_type(v) for v in vals]
        if all(c in {"int", "tuple", "list"} for c in canonical):
            return ["int"]
        if all(c in {"string", "callable", "str"} for c in canonical):
            return ["string"]
    return vals


def dedup_functionality(semantics: dict) -> list:
    """
    返回去掉重复 `scenario` 的 functionality 场景，截断到 MAX_FUNCTIONALITY
    （类的方法是独立 API，不属于类自身的行为）。
    """
    funcs = semantics.get("functionality") or []
    seen = set()
    out = []
    for f in funcs:
        if not isinstance(f, dict):
            continue
        key = f.get("scenario") or " ".join(f.get("variations") or [])
        if key not in seen:
            seen.add(key)
            out.append(f)
        if len(out) >= config.MAX_FUNCTIONALITY:
            break
    return out


def dedup_examples(semantics: dict) -> list:
    """返回按 `code`（strip 后）去重的代码示例。"""
    exs = semantics.get("example") or []
    seen = set()
    out = []
    for e in exs:
        if not isinstance(e, dict):
            continue
        key = (e.get("code") or "").strip()
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def param_value_lists(semantics: dict, decompose: dict = None) -> dict:
    """
    返回 {参数名: [文档取值...]}（去重后）。

    优先使用分解阶段（step3）的文档取值空间——其中仅在文档明确列出时才含
    子类（"Tensor:double"）；缺失参数回退到提取阶段（step2）的类型名。
    """
    dec_param = (decompose or {}).get("param") or {}
    ext_param = semantics.get("param") or {}
    names = set(dec_param) | set(ext_param)
    out = {}
    for name in names:
        vals = dec_param.get(name)
        if vals is None:
            info = ext_param.get(name)
            vals = info.get("values") if isinstance(info, dict) else None
        out[name] = _normalize_values(vals)
    return out


def collapse_dimensions(param_vs: dict, compat: dict) -> list:
    """
    将 same-dtype（类型绑定）组折叠为单一维度。

    LLM 可能把一条绑定链拆成相互重叠的 pair（都指向同一主参数，如
    [lr,beta1_power]、[beta1,beta1_power]...），因此先用并查集把重叠组合并成
    连通分量。每个分量只贡献一次主成员（取值列表最长的成员）的取值列表，
    而不是各成员取值数的乘积。
    """
    groups = [g for g in (compat or {}).get("same_dtype", []) if isinstance(g, list)]

    # 对组内出现过的参数做并查集（合并重叠组）
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for group in groups:
        members = [p for p in group if p in param_vs]
        if len(members) < 2:
            continue
        for m in members:
            find(m)
        for a, b in zip(members, members[1:]):
            union(a, b)

    comps = {}
    for m in parent:
        comps.setdefault(find(m), []).append(m)

    grouped = set(parent.keys())
    dims = []
    for members in comps.values():
        primary = max(members, key=lambda m: len(param_vs[m]))
        dims.append((members, list(param_vs[primary])))

    for p, v in param_vs.items():
        if p not in grouped:
            dims.append(([p], v))
    return dims


def cardinalities(semantics: dict, decompose: dict = None) -> dict:
    """
    计算单个 API 五个维度（去重、same-dtype 折叠后）的基数。

    返回:
        {"d": int, "c": int, "p": int, "f": int, "e": int}
    """
    d = 1
    c = 1
    f = len(dedup_functionality(semantics)) or 1
    e = len(dedup_examples(semantics)) or 1

    param_vs = param_value_lists(semantics, decompose)
    compat = (decompose or {}).get("compatibility") or {}
    p = 1
    for _, values in collapse_dimensions(param_vs, compat):
        p *= max(1, len(values))

    return {"d": d, "c": c, "p": p, "f": f, "e": e}


def full_count(cards: dict) -> int:
    """|C_full| = |V_d| * |V_c| * |V_p| * |V_f| * |V_e|。"""
    return cards["d"] * cards["c"] * cards["p"] * cards["f"] * cards["e"]


def iter_full_combinations(param_vs: dict, compat: dict, semantics: dict = None,
                           max_combinations: int = None):
    """
    确定性枚举全组合空间（参数维度，same-dtype 组折叠后）。

    每个组合是 {参数名: 取值} 字典；折叠组内所有绑定参数共享同一取值。
    max_combinations 限制产出数量（None = 不限制）。
    """
    import itertools

    dims = collapse_dimensions(param_vs, compat)
    n = 0
    value_lists = [values for _, values in dims]
    for combo in itertools.product(*value_lists):
        assign = {}
        for (names, _), val in zip(dims, combo):
            for nm in names:
                assign[nm] = val
        yield assign
        n += 1
        if max_combinations is not None and n >= max_combinations:
            return
