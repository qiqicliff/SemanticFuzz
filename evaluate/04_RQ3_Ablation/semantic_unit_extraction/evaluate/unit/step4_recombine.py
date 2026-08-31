"""
Step 4: full Cartesian recombination -> C_full (with dedup).

The full combination space is the Cartesian product over the five semantic
units' value spaces:

    C_full = V_d x V_c x V_p x V_f x V_e

Before computing the product, redundant values are removed (去重):
    - each parameter's value list is deduplicated (exact, order-preserving)
    - functionality scenarios are deduplicated by `scenario`
    - code examples are deduplicated by `code`

Cardinalities (indivisible units that are absent contribute a single "empty"
option, so they never zero the product):
    |V_d| = 1                 (definition, always one value)
    |V_c| = 1                 (syntactic constraint, indivisible 0-1 value)
    |V_p| = prod_i |values(param_i)|   (dedup'd parameter value space)
    |V_f| = max(1, #dedup'd functionality)
    |V_e| = max(1, #dedup'd examples)
"""

import json
import logging
import re

from . import config

log = logging.getLogger("unit.recombine")


def _list_size(vals):
    """Value-space size with the 'empty -> 1 empty option' convention."""
    if vals is None:
        return 1
    if isinstance(vals, (list, tuple)):
        return len(vals) if len(vals) > 0 else 1
    return 1


def _key(v):
    """Hashable dedup key (handles the occasional nested list/dict value)."""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    return v


def _dedup(vals):
    """Deduplicate a list, preserving order, by a hashable key."""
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
    """Lowercase and strip generic args: 'tuple[int]'/'Tuple[int]'/'tuple of ints' -> 'tuple'.

    Digits are KEPT so dtype names are preserved: 'int64' -> 'int64', not 'int'."""
    s = str(v).lower().strip()
    m = re.match(r"^[a-z0-9]+", s)
    return m.group(0) if m else s


def _normalize_values(vals):
    """
    Normalize a parameter's value list to the strictest document reading:
      1. dedup
      2. drop "None" (optional-ness is not a semantic value)
      3. collapse bool variants (bool:True/bool:False -> "bool")
      4. merge spelling aliases of one role — only for BARE type names (no ':'
         subtype, so documented enums like 'str:rgb' and dtypes 'float32' stay):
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

    # merge spelling aliases only when every value is a bare type name (no ':')
    if all(isinstance(v, str) and ":" not in v for v in vals):
        canonical = [_canonical_type(v) for v in vals]
        if all(c in {"int", "tuple", "list"} for c in canonical):
            return ["int"]
        if all(c in {"string", "callable", "str"} for c in canonical):
            return ["string"]
    return vals


def dedup_functionality(semantics: dict) -> list:
    """
    Return functionality scenarios with duplicate `scenario` removed, capped at
    MAX_FUNCTIONALITY (a class's methods are separate APIs, not its own behavior).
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
    """Return code examples with duplicate `code` (stripped) removed."""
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
    Return {param_name: [documented values...]} (deduplicated).

    Prefers the decomposition's documented value space (Step 3), which may
    include subtypes ONLY where the doc lists them ("Tensor:double"). Falls back
    to the extraction's type names when a param is missing from decomposition.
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
    Collapse same-dtype (type-binding) groups into single dimensions.

    The LLM may split one binding chain into overlapping pairs (all referencing
    one primary, e.g. [lr,beta1_power], [beta1,beta1_power], ...), so we first
    merge overlapping groups via union-find into connected components. Each
    component then contributes the primary (fullest) member's value list once,
    instead of the product of its members' value counts.
    """
    groups = [g for g in (compat or {}).get("same_dtype", []) if isinstance(g, list)]

    # union-find over params appearing in groups (merge overlapping groups)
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
    Compute the five per-dimension (deduplicated, same-dtype-collapsed)
    cardinalities for one API.

    Returns:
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
    """|C_full| = |V_d| * |V_c| * |V_p| * |V_f| * |V_e|."""
    return cards["d"] * cards["c"] * cards["p"] * cards["f"] * cards["e"]
