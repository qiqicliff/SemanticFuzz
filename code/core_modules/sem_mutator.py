"""语义镜像变异（sem-mirror）：MirrorFuzz 的 boundary/type/shape 三策略
+ SF 独有的分解语义信息（decompose.jsonl 参数类型 / compatibility 约束），
确定性规则实现，无 LLM。

设计目标（对齐 MirrorFuzz 的收敛性）：
    每 API 至多 6 个变体（Mirror 是 3 个），只做参数空间定向变换，
    不做参数值组合枚举（apiFuzz 的爆炸源），执行预算与 Mirror 同量级。

策略（每个变体一处正交编辑）：
    b1 边界值：目标 API 调用内首个数值字面量 → 通用边界值
    b2 约束违反：decompose.same_dtype 参数对 → 强制 dtype 不一致
    t1 dtype 轮换：文件内首个 dtype= kw → 类型表轮换
    t2 dtype 注入：无 dtype 的张量构造 → 注入对立 dtype
    s1 形状变换：shape 类列表 → 空形状/降维/大形状
    s2 形状注入：Tensor 类型参数（语义表）→ 包一层 reshape(-1)

正确性要点：每个变体都独立 parse → 重新发现锚节点 → 原地编辑 → unparse，
保证锚节点引用与被编辑树一致。
"""

import ast
import json
import os
import re

import semantic_dedup

MAX_LINES = 400
MAX_VARIANTS_PER_API = 6

_TF_DTYPES = ["tf.float16", "tf.int32", "tf.bool"]
_TORCH_DTYPES = ["torch.float16", "torch.int32", "torch.bool"]
_BOUNDARY = ["0", "-1", "1", "float('inf')", "float('nan')", "1e30"]
_SHAPE_MUTS = ["[]", "[0]", "[1024, 1024]"]


# --------------------------------------------------------------------------
def load_sem_info(leg_dir):
    """{api: {"param": {...}, "compat": {...}}}，来自 decompose.jsonl。"""
    sem = {}
    dec = os.path.join(leg_dir, "decompose.jsonl")
    if os.path.exists(dec):
        for line in open(dec, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            api = r.get("api_name")
            if api:
                sem[api] = {"param": r.get("param") or {},
                            "compat": r.get("compatibility") or {}}
    return sem


def _call_name(node):
    fn = node.func
    parts = []
    while isinstance(fn, ast.Attribute):
        parts.append(fn.attr)
        fn = fn.value
    if isinstance(fn, ast.Name):
        parts.append(fn.id)
    return ".".join(reversed(parts))


def _api_called(code, api):
    tail = re.escape(api.split(".")[-1])
    return re.search(r"\b" + tail + r"\s*\(", code) is not None


def _find_api_calls(tree, api):
    tail = api.split(".")[-1]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            nm = _call_name(node)
            if nm == api or nm.endswith("." + api) or nm == tail:
                out.append(node)
    return out


def _tensor_ctors(tree, lib):
    pfx = "tf" if lib == "tensorflow" else "torch"
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            nm = _call_name(node).split(".")[-1]
            if nm in ("constant", "tensor", "zeros", "ones", "randn",
                      "rand", "fill", "Variable"):
                out.append(node)
    return out


def _val(expr):
    return ast.parse(expr, mode="eval").body


# --------------------------------------------------------------------------
# 策略：每个返回若干编辑函数（作用于同一棵 tree 的节点，原地修改）
# --------------------------------------------------------------------------
def st_boundary(tree, calls, sem, lib):
    plans = []
    call = calls[0] if calls else None
    if call is None:
        return plans
    nums = [n for n in ast.walk(call)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)]
    if not nums:
        return plans
    tgt = nums[0]
    for b in _BOUNDARY:
        def make(b=b):
            def fn(node):
                if node is tgt:
                    return _val(b)
                return None
            return fn
        plans.append(make())
    return plans


def st_constraint(tree, calls, sem, lib):
    pairs = (sem.get("compat") or {}).get("same_dtype") or []
    plans = []
    dts = _TF_DTYPES if lib == "tensorflow" else _TORCH_DTYPES
    for pr in pairs[:2]:
        if not isinstance(pr, (list, tuple)) or len(pr) < 2:
            continue
        b = pr[1]

        def make(b=b):
            def fn(node):
                if isinstance(node, ast.Call) and node in calls:
                    for kw in node.keywords:
                        if kw.arg == b:
                            for k2 in node.keywords:
                                if k2.arg == "dtype":
                                    k2.value = _val(dts[2])
                                    return node
                            node.keywords.append(ast.keyword(
                                arg="dtype", value=_val(dts[2])))
                            return node
                return None
            return fn
        plans.append(make())
    return plans


def st_dtype_cycle(tree, calls, sem, lib):
    kw0 = None
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "dtype":
            kw0 = node
            break
    if kw0 is None:
        return []
    dts = _TF_DTYPES if lib == "tensorflow" else _TORCH_DTYPES
    plans = []
    for d in dts:
        def make(d=d):
            def fn(node):
                if node is kw0:
                    node.value = _val(d)
                    return node
                return None
            return fn
        plans.append(make())
    return plans


def st_dtype_inject(tree, calls, sem, lib):
    tgt = None
    for c in _tensor_ctors(tree, lib):
        if not any(k.arg == "dtype" for k in c.keywords):
            tgt = c
            break
    if tgt is None:
        return []
    d = "tf.int32" if lib == "tensorflow" else "torch.int32"

    def fn(node):
        if node is tgt:
            node.keywords.append(ast.keyword(arg="dtype", value=_val(d)))
            return node
        return None
    return [fn]


def _shape_holder(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ("shape", "size") \
                and isinstance(node.value, (ast.List, ast.Tuple)):
            return node
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 2 \
                and all(isinstance(e, ast.Constant)
                        and isinstance(e.value, int) for e in node.elts):
            return node
    return None


def st_shape(tree, calls, sem, lib):
    holder = _shape_holder(tree)
    if holder is None:
        return []
    plans = []
    for v in _SHAPE_MUTS:
        def make(v=v):
            def fn(node):
                if node is holder:
                    if isinstance(node, ast.keyword):
                        node.value = _val(v)
                        return node
                    els = [x.strip() for x in v.strip("[]").split(",") if x]
                    node.elts = [_val(x) for x in els] or []
                    return node
                return None
            return fn
        plans.append(make())
    return plans


def st_shape_inject(tree, calls, sem, lib):
    params = sem.get("param") or {}
    tens = [a for a, ts in params.items()
            if any("tensor" in str(t).lower() for t in ts)]
    call = calls[0] if calls else None
    if call is None or not tens:
        return []
    kw = next((k for k in call.keywords if k.arg in tens), None)
    if kw is None:
        return []
    pfx = "tf" if lib == "tensorflow" else "torch"
    inner = ast.unparse(kw.value)

    def fn(node):
        if node is kw:
            node.value = _val(f"{pfx}.reshape({inner}, [-1])")
            return node
        return None
    return [fn]


_STRATS = [("b", st_boundary), ("c", st_constraint),
           ("t", st_dtype_cycle), ("t2", st_dtype_inject),
           ("s", st_shape), ("s2", st_shape_inject)]


# --------------------------------------------------------------------------
def sem_mutate_api(api_name, seed_code, out_dir, leg_dir, lib,
                   sem_info=None, max_variants=MAX_VARIANTS_PER_API):
    """物化 sem_*.py 变体；返回数量。幂等（目录已有 sem_* 则跳过）。"""
    if [f for f in os.listdir(out_dir) if f.startswith("sem_")]:
        return 0
    if not _api_called(seed_code, api_name):
        return 0
    sem = (sem_info or {}).get(api_name) or {}
    try:
        base_tree = ast.parse(seed_code)
    except SyntaxError:
        return 0
    base_key = semantic_dedup.ast_key(seed_code)
    base_src = ast.unparse(base_tree)
    n = 0
    meta = []
    for tag, strat in _STRATS:
        if n >= max_variants:
            break
        try:
            scratch = ast.parse(seed_code)
            editors = strat(scratch, _find_api_calls(scratch, api_name),
                            sem, lib)
        except Exception:
            continue
        for i in range(len(editors)):
            if n >= max_variants:
                break
            try:
                tree = ast.parse(seed_code)
                eds = strat(tree, _find_api_calls(tree, api_name), sem, lib)
                if i >= len(eds):
                    break
                class _V(ast.NodeTransformer):
                    def generic_visit(self, node):
                        r = eds[i](node)
                        if r is not None:
                            ast.copy_location(r, node)
                            ast.fix_missing_locations(r)
                            return r
                        return super().generic_visit(node)
                tree = _V().visit(tree)
                ast.fix_missing_locations(tree)
                code = ast.unparse(tree)
                if not code.strip() or code == base_src:
                    continue
                if len(code.splitlines()) > MAX_LINES:
                    continue
                k = semantic_dedup.ast_key(code)
                if k is None or k == base_key:
                    continue
                path = os.path.join(out_dir, f"sem_{tag}{i}.py")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code if code.endswith("\n") else code + "\n")
                meta.append({"file": os.path.basename(path),
                             "api": api_name, "strategy": tag})
                n += 1
            except Exception:
                continue
    if meta:
        with open(os.path.join(out_dir, "sem_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for r in meta:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n
