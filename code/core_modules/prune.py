"""
Step 5: 语法错误剪枝 -> 有效组合空间 U（精确，非 pairwise）。

语法有效性谓词 Phi(c) 由分解阶段（step3）标注的兼容性约束组装：

    Phi(c) =  (c 内任一 same-dtype 组无混合子类)
          and (c 不含任何互斥的 (参数,取值) 对)
          and (每条 "if X=v then Y∈{…}" 依赖成立)

占主导地位的约束是 `same_dtype`（参数类型绑定，如 "lr: Must have the same
type as grad"）。我们不枚举绑定参数的笛卡尔积（19^6）再剪枝，而是把每个
same-dtype 组**折叠**成一个维度，其取值空间取成员取值列表的交集口径（主成
员列表），该组贡献 |shared| 而非乘积，得到精确有效计数：

    |U| = |V_d| * |V_c| * |V_f| * |V_e| * (# 满足 Phi 的参数赋值数)

其中 # 有效参数赋值在折叠后的维度（组 + 独立参数）上枚举得出。无 pairwise
近似。与 evaluate/unit/step5_prune.py 严格一致。
"""

import itertools
import re

import config
from gold_extractor import extract_gold_value_space
from recombine import cardinalities, collapse_dimensions, full_count, param_value_lists

_SYNONYMS = {"string": "str", "boolean": "bool", "number": "int", "integer": "int",
             "floating": "float", "real": "float", "array": "tensor", "ndarray": "tensor",
             "np.ndarray": "tensor", "numpy.ndarray": "tensor", "scalar": "int",
             "numpy": "tensor", "nonetype": "none"}
_NEUTRAL = {"默认", "none", "未标注类型"}
# 提取器偶尔输出的不可靠"类型名"（并非真实类型）
_UNRELIABLE_DOC = _NEUTRAL | {"undefined", "enum.enum", "enum", "object",
                              "optional", "false", "true"}
_DTYPE_RE = re.compile(r"^(?:u?int|u?float|complex|bool|half|bfloat|qint|quint)(?:8|16|32|64|128)?$")


def _subtype(value: str) -> str:
    """'Tensor:double' -> 'double'; 'Tensor' -> 'Tensor'; 'torch.dtype:float32' -> 'float32'。"""
    if not isinstance(value, str):
        return str(value)
    return value.split(":", 1)[1] if ":" in value else value


def _split_top_level(s):
    """按顶层逗号切分（不切 [ ] 内部）。"""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return [p for p in parts if p.strip()]


def _type_primary(t):
    """单个类型表达式的主类型（处理 Union[...]/Optional[...]/容器[...] 注解）。"""
    t = str(t).strip().lower()
    t = re.sub(r"^(tf|torch|oneflow|paddle)\.", "", t)
    t = re.sub(r"\s+of\s+(int|float)s?\b.*$", "", t)
    if t.startswith("union["):
        inner = t[len("union["):-1] if t.endswith("]") else t[len("union["):]
        out = set()
        for m in _split_top_level(inner):
            out |= _type_primary(m)
        return out if out else {"union"}
    if t.startswith("optional["):
        inner = t[len("optional["):-1] if t.endswith("]") else t[len("optional["):]
        return _type_primary(inner) | {"none"}
    m = re.match(r"^([a-z_][a-z0-9_]*)\[", t)
    if m:
        return {m.group(1)}
    if ":" in t:
        t = t.split(":", 1)[0]             # "Tensor:float32" -> "tensor"
    return {_SYNONYMS.get(t, t)}


def _primary_types(v):
    """取值的主类型集合（先按 'int or tuple' / '|' 切分，再解析 Union/Optional/容器注解）。"""
    s = str(v).strip()
    toks = re.split(r"\s+or\s+|\|", s)
    out = set()
    for t in toks:
        out |= _type_primary(t)
    return out


def _doc_types(semantics, help_msg=None):
    """
    用于取值类型一致性检查的文档参数取值空间。

    有 help_msg 时使用与 re_imp_bond 的 gold 对齐的确定性提取器（dtype 列表 /
    枚举 / 'param (type):' / 描述推断）；否则回退 LLM 提取器的 param.values。
    """
    if help_msg:
        try:
            return extract_gold_value_space(help_msg, semantics).get("param", {})
        except Exception:
            pass
    dt = {}
    for p, info in (semantics.get("param") or {}).items():
        if isinstance(info, dict) and info.get("values"):
            dt[p] = info["values"]
    return dt


def _is_dtype(v):
    """v 是否为裸 dtype 名（float32、int64、half、bfloat16...）。"""
    s = str(v).strip().lower()
    return bool(_DTYPE_RE.match(s)) or s in {"double"}


def check_assignment(assign: dict, compat: dict, doc_types: dict = None):
    """
    对一个具体组合求三步有效性谓词 Phi：
      1) 类型兼容 — same-dtype 组共享同一子类，无互斥共现取值；
      2) 取值类型一致 — 每个取值的主类型匹配参数的文档类型
         （捕捉过度枚举 / 类型不匹配）；
      3) 参数依赖 — "if X=v then Y∈{…}"。

    返回 (valid: bool, reason: str 或 None)。
    """
    # 1) same-dtype 组不得混合子类。
    for group in compat.get("same_dtype", []):
        if not isinstance(group, list):
            continue
        seen = {}
        for p in group:
            if p in assign and assign[p] is not None:
                seen[p] = _subtype(assign[p])
        if len(set(seen.values())) > 1:
            return False, "type_incompatibility"

    # 1') 显式互斥共现取值。
    for pairs in compat.get("incompatible_pairs", []):
        if not isinstance(pairs, list) or not pairs:
            continue
        if all(isinstance(e, dict) and assign.get(e.get("param")) == e.get("value")
               for e in pairs):
            return False, "type_incompatibility"

    # 2) 取值类型一致（取值主类型 vs 文档类型）。
    for p, v in assign.items():
        if doc_types is None or p not in doc_types:
            continue
        if str(v).strip().lower() in _NEUTRAL:
            continue
        dp = set()
        for t in doc_types[p]:
            ts = str(t).strip().lower()
            if ts in _UNRELIABLE_DOC or "<" in ts:
                continue  # 不可靠 / 非类型的"文档类型"
            dp |= _primary_types(t)
        if not dp:
            continue
        if _primary_types(v).issubset(dp):
            continue
        # 裸 dtype（float32/int64/...）是 Tensor/dtype 的合法子类
        if _is_dtype(v) and ({"tensor", "dtype"} & dp):
            continue
        return False, "type_inconsistency"

    # 3) 参数依赖。
    for dep in compat.get("dependencies", []):
        if not isinstance(dep, dict):
            continue
        iff = dep.get("if") or {}
        then = dep.get("then") or {}
        ip, iv = iff.get("param"), iff.get("value")
        tp, tvs = then.get("param"), then.get("values") or []
        if ip in assign and (iv is None or assign[ip] == iv):
            if tp in assign and tvs and assign[tp] not in tvs:
                return False, "dependency"

    return True, None


# 向后兼容的内部名
_check_assignment = check_assignment


def valid_param_assignments(semantics: dict, decompose: dict, compat: dict,
                            help_msg: str = None):
    """
    Phi 之下的精确有效参数赋值数。

    same-dtype 组折叠为单一维度（成员取值列表的主成员口径）；其余维度为
    独立参数。联合枚举在折叠后的维度上进行，因此绑定参数贡献*共享*取值数
    而非乘积。

    返回 (count:int, exact:bool, reason_hist:{str:int})。
    """
    param_vs = param_value_lists(semantics, decompose)
    compat = compat or {}
    doc_types = _doc_types(semantics, help_msg)

    dims = collapse_dimensions(param_vs, compat)

    total = 1
    for _, values in dims:
        total *= max(1, len(values))

    if total > config.ENUM_CAP:
        import logging
        logging.getLogger("sf.prune").warning(
            "折叠后枚举过大（%d > %d）；有效计数标记为估计值", total, config.ENUM_CAP)
        return total, False, {"estimate": total}

    valid = 0
    hist = {}
    value_lists = [values for _, values in dims]
    for combo in itertools.product(*value_lists):
        assign = {}
        for (names, _), val in zip(dims, combo):
            for n in names:
                assign[n] = val
        ok, reason = check_assignment(assign, compat, doc_types)
        if ok:
            valid += 1
        else:
            hist[reason] = hist.get(reason, 0) + 1

    return valid, True, hist


def enumerate_valid_param_assignments(semantics: dict, decompose: dict,
                                      compat: dict, help_msg: str = None,
                                      max_assignments: int = None,
                                      visit_cap: int = None):
    """
    枚举（而非仅计数）Phi 之下的有效参数赋值，供测试代码生成使用。

    枚举顺序与 valid_param_assignments 的计数顺序一致（itertools.product 的
    确定性顺序），因此前 max_assignments 个有效赋值是确定性的。

    visit_cap 限制最多访问的组合总数（itertools.product 是惰性的，逐个产出
    不会内存爆炸；上限只是防御扫描时间失控）。

    返回 (assignments: list[dict], pruned_count: int, visit_truncated: bool)。
    pruned_count 为扫描过程中被剪枝掉的组合数。
    """
    param_vs = param_value_lists(semantics, decompose)
    compat = compat or {}
    doc_types = _doc_types(semantics, help_msg)

    dims = collapse_dimensions(param_vs, compat)
    visit_cap = visit_cap or config.ENUM_CAP

    valid, pruned = [], 0
    visited = 0
    value_lists = [values for _, values in dims]
    for combo in itertools.product(*value_lists):
        visited += 1
        if visited > visit_cap:
            break
        assign = {}
        for (names, _), val in zip(dims, combo):
            for n in names:
                assign[n] = val
        ok, _ = check_assignment(assign, compat, doc_types)
        if ok:
            valid.append(assign)
            if max_assignments is not None and len(valid) >= max_assignments:
                break
        else:
            pruned += 1
    truncated = visited > visit_cap
    return valid, pruned, truncated


def evaluate_api(semantics: dict, decompose: dict, help_msg: str = None) -> dict:
    """
    计算单个 API 的 full_count（朴素笛卡尔积）与 valid_count
    （三步剪枝后的精确值：类型兼容 + 取值类型一致 + 依赖）。
    """
    cards = cardinalities(semantics, decompose)
    fc = full_count(cards)

    compat = (decompose or {}).get("compatibility") or {}
    valid_p, exact, hist = valid_param_assignments(semantics, decompose, compat, help_msg)

    non_param_factor = cards["d"] * cards["c"] * cards["f"] * cards["e"]
    valid_count = non_param_factor * valid_p

    return {
        "cardinalities": cards,
        "full_count": fc,
        "valid_count": valid_count,
        "valid_param_assignments": valid_p,
        "exact": exact,
        "prune_reasons": hist,
        "validity_ratio": (valid_count / fc) if fc else None,
    }
