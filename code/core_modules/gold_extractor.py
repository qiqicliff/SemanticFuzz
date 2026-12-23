#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deterministic gold-standard extractor for the multi-dimensional benchmark.

Given an API help message + the hand-annotated 5-category semantics (the existing
40-API benchmark), this extracts the *documented* ground truth for three tasks:

  E1  value-space : per-parameter documented value space (dtype list / enum /
                    type names) + functionality scenarios.
  E3  boundary    : documented type-binding ("same type as X"), mutual
                    exclusivity, and value-range constraints.

Everything is extracted from the documentation text itself (not from the LLM),
so it is an independent reference for evaluating the decomposer / boundary
inference.
"""

import json
import re

_TYPE_NAMES = {
    "tensor", "int", "float", "str", "string", "bool", "list", "tuple",
    "number", "none", "callable", "object", "pathlike", "true", "false",
    "dtype", "array_like", "numpy.array", "sparsetensor", "sourcetensor",
    "default", "optional", "required",
}


def _param_section(help_msg, pname):
    """Return the lines of the param's doc section (def line + continuation)."""
    if not help_msg:
        return []
    lines = help_msg.split("\n")
    def_pat = re.compile(r"^\s*\|?\s*([A-Za-z_][\w.]*)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
    out = []
    capturing = False
    for line in lines:
        m = def_pat.match(line)
        if m:
            if capturing:
                break
            if m.group(1) == pname:
                capturing = True
                out.append(m.group(2))
        elif capturing:
            out.append(line)
    return out


def extract_dtype_list(help_msg, pname):
    """
    Extract a documented dtype list, e.g.
      "x: Must be one of the following types: `bfloat16`, `half`, ..."
    Returns a list of dtype names, or [].
    """
    section = "\n".join(_param_section(help_msg, pname))
    if not section:
        return []
    m = re.search(r"one of the following types:\s*(.+)", section, re.I)
    if not m:
        m = re.search(r"from:\s*(.+)", section, re.I)
    if not m:
        return []
    tail = m.group(1)
    # stop at sentence end ('.' followed by space/newline, or a new clause)
    tail = re.split(r"\.\s", tail)[0]
    types = re.findall(r"`([^`]+)`", tail) or re.findall(r"([\w.]+)", tail)
    out = []
    for t in types:
        t = t.strip().strip(",;.")
        # strip 'tf.' / 'torch.' prefix for the raw dtype name
        t = re.sub(r"^(tf|torch)\.", "", t)
        if not t or t.lower() in _TYPE_NAMES:
            continue
        if t not in out:
            out.append(t)
    # A dtype-list param is a Tensor ("A Tensor. Must be one of the following
    # types: ..."), so keep the "Tensor" primary type as a prefix.
    if out and re.search(r"\btensor\b", section.lower()):
        out = [f"Tensor:{t}" for t in out]
    return out


def extract_enum_list(help_msg, pname):
    """Extract a documented enum list ("One of 'x', 'y' ...")."""
    section = "\n".join(_param_section(help_msg, pname))
    low = section.lower()
    if "one of" not in low or "following types" in low:
        return []
    # first line is the def line
    first = _param_section(help_msg, pname)[0] if _param_section(help_msg, pname) else ""
    vals = (re.findall(r'"([^"]+)"', first)
            + re.findall(r"'([^']+)'", first)
            + re.findall(r"`([^`]+)`", first))
    out = []
    for v in vals:
        v = v.strip()
        if len(v) >= 2 and v[0] in "\"'`" and v[-1] == v[0]:
            v = v[1:-1]
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
            continue
        if v.lower() in _TYPE_NAMES or re.match(r"^[a-z]+\d+$", v):
            continue
        if v not in out:
            out.append(v)
    return out if len(out) >= 2 else []


def split_type_names(vals):
    """Split a documented type string into tokens:
    'int or tuple of ints' -> ['int','tuple of ints']; 'int|list|tuple' -> ['int','list','tuple']."""
    if isinstance(vals, list):
        vals = vals[0] if vals else ""
    if not isinstance(vals, str):
        return [str(vals)] if vals else []
    toks = re.split(r"\s+or\s+|\||,", vals)
    return [t.strip() for t in toks if t.strip()]


def infer_types_from_desc(desc):
    """Infer documented type keywords from a torch-style description
    ('input tensor of shape ...', 'Can be a single number or a tuple ...')."""
    dl = (desc or "").lower()
    types = []
    if "tensor" in dl or "array" in dl or " of shape" in dl or "filters" in dl:
        types.append("Tensor")
    if "tuple" in dl:
        types.append("tuple")
    if "single number" in dl or "scalar" in dl or re.search(r"\bint(?:eger)?\b", dl):
        types.append("int")
    if "string" in dl or "'valid'" in dl or "'same'" in dl or '"valid"' in dl:
        types.append("str")
    if re.search(r"\bbool(?:ean)?\b", dl):
        types.append("bool")
    if "dtype" in dl:
        types.append("dtype")
    return types if types else ["未标注类型"]


def extract_same_as(help_msg, pname):
    """Return the target param X if the doc says 'same type as X', else None."""
    section = "\n".join(_param_section(help_msg, pname))
    m = re.search(r"same (?:type|dtype) as [`\"]?([A-Za-z_][\w.]*)", section.lower())
    return m.group(1) if m else None


def extract_type_from_parens(help_msg, pname):
    """Extract the type from a 'param (type):' signature, e.g.
    'x (Tensor|np.ndarray|list|tuple|scalar):' -> ['Tensor','np.ndarray','list','tuple','scalar']."""
    for line in (help_msg or "").split("\n"):
        m = re.match(rf"^\s*\|?\s*{re.escape(pname)}\s*\(([^)]*)\)\s*:", line)
        if m:
            toks = re.split(r"\||,|\s+or\s+", m.group(1))
            return [t.strip() for t in toks if t.strip()]
    return []


def extract_gold_value_space(help_msg, gt_semantics):
    """
    E1 gold: {param_name: [documented values]} + functionality scenarios.

    A param documented as "same type as X" inherits X's value space (it is
    bound to X, not independently enumerated) — this mirrors how the boundary
    (E3) records the binding, and how the recomposer collapses the group.
    """
    param_gold = {}
    for pname, pinfo in (gt_semantics.get("param") or {}).items():
        dtypes = extract_dtype_list(help_msg, pname)
        enums = extract_enum_list(help_msg, pname)
        if dtypes:
            param_gold[pname] = dtypes
        elif enums:
            param_gold[pname] = enums
        else:
            vals = split_type_names(pinfo.get("values"))
            if not vals or all(v in ("未标注类型",) for v in vals):
                ptypes = extract_type_from_parens(help_msg, pname)
                desc = pinfo.get("description") if isinstance(pinfo, dict) else ""
                vals = ptypes if ptypes else infer_types_from_desc(desc)
            param_gold[pname] = vals

    # second pass: "same type as X" -> inherit X's value space
    for pname in param_gold:
        target = extract_same_as(help_msg, pname)
        if target and target in param_gold:
            param_gold[pname] = param_gold[target]

    func_gold = []
    for f in (gt_semantics.get("functionality") or []):
        if isinstance(f, dict) and f.get("scenario"):
            func_gold.append(f["scenario"])
    return {"param": param_gold, "functionality": func_gold}


def extract_gold_boundary(help_msg, gt_semantics):
    """
    E3 gold: documented constraints.
      same_dtype: [ [param, X] ... ] from "Must have the same type as `X`"
      exclusive:  [ [a, b] ... ] from "mutually exclusive"
      value_range:[ {param, constraint} ] from "in [-N, N)" / "must be in"
    """
    lines = (help_msg or "").split("\n")
    same_dtype = []
    exclusive = []
    value_range = []

    for i, line in enumerate(lines):
        low = line.lower()
        # same type as X
        m = re.search(r"same (?:type|dtype) as [`\"]?([A-Za-z_][\w.]*)", low)
        if m:
            target = m.group(1)
            # the param name is the def line at the start of this section
            pname = None
            for j in range(i, -1, -1):
                dm = re.match(r"^\s*\|?\s*([A-Za-z_][\w.]*)\s*(?:\([^)]*\))?\s*:", lines[j])
                if dm:
                    pname = dm.group(1)
                    break
            if pname and pname != target:
                same_dtype.append([pname, target])
        # mutually exclusive
        if "mutually exclusive" in low:
            names = re.findall(r"([A-Za-z_][\w.]*)\s+and\s+([A-Za-z_][\w.]*)", line)
            if not names:
                # "device and placement are mutually exclusive" -> find two idents before 'are'
                pre = line[:line.lower().find("mutually exclusive")]
                idents = re.findall(r"[A-Za-z_][\w.]*", pre)
                if len(idents) >= 2:
                    names = [(idents[-2], idents[-1])]
            for a, b in names:
                if a.lower() not in ("are", "is", "and", "the"):
                    exclusive.append([a, b])
        # value range
        rng = re.search(r"(?:must be|in)\s+[`\"]?\[?\s*(-?[A-Za-z0-9.]*)\s*,\s*(-?[A-Za-z0-9.]+)\s*\)?[`\"]?", low)
        if rng:
            pname = None
            for j in range(i, -1, -1):
                dm = re.match(r"^\s*\|?\s*([A-Za-z_][\w.]*)\s*(?:\([^)]*\))?\s*:", lines[j])
                if dm:
                    pname = dm.group(1)
                    break
            if pname:
                value_range.append({"param": pname, "constraint": line.strip()})

    # keep only bindings whose members are actual parameter names
    param_names = set((gt_semantics.get("param") or {}).keys())
    same_dtype = [[a, b] for a, b in same_dtype if a in param_names and b in param_names]
    exclusive = [[a, b] for a, b in exclusive if a in param_names and b in param_names]

    return {"same_dtype": same_dtype, "exclusive": exclusive, "value_range": value_range}


if __name__ == "__main__":
    import sys, os
    SF = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    bench = json.load(open(os.path.join(SF, "evaluate/re_imp_bond/data/bench_40.json")))
    for api, v in list(bench.items())[:3]:
        gvs = extract_gold_value_space(v["help_msg"], v["gt_semantics"])
        gb = extract_gold_boundary(v["help_msg"], v["gt_semantics"])
        print("=" * 60)
        print(api)
        print("  param value space:")
        for k, vals in gvs["param"].items():
            print(f"    {k}: {vals}")
        print("  functionality:", len(gvs["functionality"]), "scenarios")
        print("  boundary same_dtype:", gb["same_dtype"])
        print("  boundary exclusive:", gb["exclusive"])
        print("  boundary value_range:", len(gb["value_range"]))
