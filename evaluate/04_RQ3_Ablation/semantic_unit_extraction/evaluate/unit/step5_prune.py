"""
Step 5: syntax-error pruning -> valid combination space U (EXACT, no pairwise).

The syntax-validity predicate Phi(c) is assembled from the compatibility
constraints the decomposer annotated in Step 3:

    Phi(c) =  (no same-dtype group inside c has mixed subtypes)
          and (c does not contain any incompatible (param,value) pair)
          and (every "if X=v then Y∈{…}" dependency holds)

The dominant constraint is `same_dtype` (parameter type-binding, e.g. "lr:
Must have the same type as grad"). Rather than enumerating the Cartesian
product of the bound parameters (19^6) and then pruning, we *collapse* each
same-dtype group into a single dimension whose value space is the intersection
of its members' value lists (19), so the group contributes |intersection|
instead of the product. The result is an EXACT valid count:

    |U| = |V_d| * |V_c| * |V_f| * |V_e| * (# valid parameter assignments)

where # valid parameter assignments is computed by enumerating the *collapsed*
dimensions (groups + independent params). No pairwise approximation.
"""

import itertools
import logging
import os
import re
import sys

from . import config
from .step4_recombine import cardinalities, collapse_dimensions, full_count, param_value_lists

# deterministic doc-type extraction (aligned with re_imp_bond's gold_extractor)
_RE_IMP_BOND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "evaluate", "re_imp_bond")
if _RE_IMP_BOND not in sys.path:
    sys.path.insert(0, _RE_IMP_BOND)
from gold_extractor import extract_gold_value_space  # noqa: E402

log = logging.getLogger("unit.prune")

_SYNONYMS = {"string": "str", "boolean": "bool", "number": "int", "integer": "int",
             "floating": "float", "real": "float", "array": "tensor", "ndarray": "tensor",
             "np.ndarray": "tensor", "numpy.ndarray": "tensor", "scalar": "int",
             "numpy": "tensor", "nonetype": "none"}
_NEUTRAL = {"默认", "none", "未标注类型"}
# unreliable "type names" the extractor sometimes emits (not real types)
_UNRELIABLE_DOC = _NEUTRAL | {"undefined", "enum.enum", "enum", "object",
                              "optional", "false", "true"}
_DTYPE_RE = re.compile(r"^(?:u?int|u?float|complex|bool|half|bfloat|qint|quint)(?:8|16|32|64|128)?$")


def _subtype(value: str) -> str:
    """'Tensor:double' -> 'double'; 'Tensor' -> 'Tensor'; 'torch.dtype:float32' -> 'float32'."""
    if not isinstance(value, str):
        return str(value)
    return value.split(":", 1)[1] if ":" in value else value


def _split_top_level(s):
    """Split on top-level commas (not inside [ ])."""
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
    """Primary type(s) of a single type expression (handles Union[...],
    Optional[...], Container[...] Python type annotations)."""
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
    """Set of normalized primary types of a value (splits 'int or tuple' / '|',
    then parses Union[...] / Optional[...] / Container[...] annotations)."""
    s = str(v).strip()
    toks = re.split(r"\s+or\s+|\|", s)
    out = set()
    for t in toks:
        out |= _type_primary(t)
    return out


def _doc_types(semantics, help_msg=None):
    """
    Documented parameter value space for the value-type consistency check.

    When help_msg is available, this uses the DETERMINISTIC extractor aligned
    with re_imp_bond's gold (dtype lists / enums / 'param (type):' / description
    inference); otherwise it falls back to the LLM extractor's param.values.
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
    """True if v is a bare dtype name (float32, int64, half, bfloat16, ...)."""
    s = str(v).strip().lower()
    return bool(_DTYPE_RE.match(s)) or s in {"double"}


def _check_assignment(assign: dict, compat: dict, doc_types: dict = None):
    """
    Evaluate the three-step validity predicate Phi on a concrete combination:
      1) type compatibility   — same-dtype groups share one subtype, no
         incompatible co-assignments;
      2) value-type consistency — every assigned value's PRIMARY type matches
         the parameter's documented type (catches over-enumeration / type
         mismatch);
      3) parameter dependency — "if X=v then Y∈{…}".

    Returns (valid: bool, reason: str or None).
    """
    # 1) same-dtype groups must not mix subtypes.
    for group in compat.get("same_dtype", []):
        if not isinstance(group, list):
            continue
        seen = {}
        for p in group:
            if p in assign and assign[p] is not None:
                seen[p] = _subtype(assign[p])
        if len(set(seen.values())) > 1:
            return False, "type_incompatibility"

    # 1') explicit incompatible co-assignments.
    for pairs in compat.get("incompatible_pairs", []):
        if not isinstance(pairs, list) or not pairs:
            continue
        if all(isinstance(e, dict) and assign.get(e.get("param")) == e.get("value")
               for e in pairs):
            return False, "type_incompatibility"

    # 2) value-type consistency (assigned value's primary type vs documented type).
    for p, v in assign.items():
        if doc_types is None or p not in doc_types:
            continue
        if str(v).strip().lower() in _NEUTRAL:
            continue
        dp = set()
        for t in doc_types[p]:
            ts = str(t).strip().lower()
            if ts in _UNRELIABLE_DOC or "<" in ts:
                continue  # unreliable / non-type "documented type"
            dp |= _primary_types(t)
        if not dp:
            continue
        if _primary_types(v).issubset(dp):
            continue
        # a bare dtype (float32/int64/...) is a valid subtype of Tensor/dtype
        if _is_dtype(v) and ({"tensor", "dtype"} & dp):
            continue
        return False, "type_inconsistency"

    # 3) parameter dependencies.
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


def valid_param_assignments(semantics: dict, decompose: dict, compat: dict,
                            help_msg: str = None):
    """
    Exact number of valid parameter assignments under Phi.

    same-dtype groups are collapsed to a single dimension (intersection of the
    members' value lists); the remaining dimensions are the independent params.
    The joint enumeration is then over these collapsed dimensions, so bound
    parameters contribute their *shared* value count, not the product.

    Returns (count:int, exact:bool, reason_hist:{str:int}).
    """
    param_vs = param_value_lists(semantics, decompose)
    compat = compat or {}
    doc_types = _doc_types(semantics, help_msg)

    dims = collapse_dimensions(param_vs, compat)

    total = 1
    for _, values in dims:
        total *= max(1, len(values))

    if total > config.ENUM_CAP:
        log.warning("collapsed enumeration too large (%d > %d); valid count "
                    "marked as estimate", total, config.ENUM_CAP)
        return total, False, {"estimate": total}

    valid = 0
    hist = {}
    value_lists = [values for _, values in dims]
    for combo in itertools.product(*value_lists):
        assign = {}
        for (names, _), val in zip(dims, combo):
            for n in names:
                assign[n] = val
        ok, reason = _check_assignment(assign, compat, doc_types)
        if ok:
            valid += 1
        else:
            hist[reason] = hist.get(reason, 0) + 1

    return valid, True, hist


def evaluate_api(semantics: dict, decompose: dict, help_msg: str = None) -> dict:
    """
    Compute full_count (naive Cartesian product) and valid_count (exact, after
    the three-step pruning: type compatibility + value-type consistency +
    dependency) for one API.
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
