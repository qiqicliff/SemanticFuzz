"""参数守卫：变异取值的类型一致性与值域先验过滤（上游预防，不做代码修复）。

动机（pytorch 10 API 冒烟归因，209 个异常变体）：
  - ~45% 类型垃圾：变量实参被替换为字符串字面量（abs(input)->abs('input')）、
    数字边界填进 Iterable[Tensor]（params=[9.2e18]）等，必然 TypeError；
  - ~36% 值域垃圾：通用浮点边界（-1.0/-7.9e16）落在 lr/eps/rho 等非负/
    单位区间参数上，必然 ValueError 且同一异常指纹重复十余次。

数据源：step2_extract 产物 extract.jsonl 的结构化参数信息
  semantics.param.<name>.values（期望类型串）与 description 中的 default 值。
  env SF_PARAM_INFO 指向 extract.jsonl；run_sf.py 在变异阶段前设置。

原则：
  - 只过滤"必然失败"的变异取值；无参数信息/不确定时一律放行（宁勿滥）；
  - 保留合法边界（0、+huge），错误探测能力不丢；
  - SF_PARAM_GUARD=0 一键回退传统为；
  - 过滤统计写入 env SF_GUARD_STATS（jsonl，供报告引用）。
"""
import atexit
import json
import os
import re

_DEFAULT_RE = re.compile(r"default:?\s*=?\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", re.I)

_INFO = None          # {api_name_lower: {param: {"values": [...], "default": float|None}}}
_STATS = {"points_total": 0, "points_dropped": 0,
          "targs_filtered": 0, "targs_kept": 0, "no_info": 0}
_STATS_PATH = None


def _enabled():
    return os.environ.get("SF_PARAM_GUARD", "1") != "0"


def load_info():
    """懒加载 extract.jsonl（env SF_PARAM_INFO），失败/缺失返回空表（不过滤）。"""
    global _INFO
    if _INFO is not None:
        return _INFO
    _INFO = {}
    path = os.environ.get("SF_PARAM_INFO", "")
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    name = e.get("api_name") or ""
                    params = (e.get("semantics") or {}).get("param") or {}
                    info = {}
                    for p, pv in params.items():
                        if not isinstance(pv, dict):
                            continue
                        desc = pv.get("description") or ""
                        m = _DEFAULT_RE.search(desc)
                        default = None
                        if m:
                            try:
                                default = float(m.group(1))
                            except ValueError:
                                default = None
                        vals = pv.get("values")
                        info[p] = {"values": vals if isinstance(vals, list) else [],
                                   "default": default}
                    if name:
                        _INFO[name.lower()] = info
        except Exception:
            _INFO = {}
    return _INFO


def _dump_stats():
    path = os.environ.get("SF_GUARD_STATS", "")
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_STATS, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


atexit.register(_dump_stats)


def _resolve_param(point):
    """mutation_point -> (param_info|None, api_info|None)。api_name 先精确后后缀匹配。"""
    info = load_info()
    if not info:
        return None, None
    api = (point.get("api_name") or "").lower()
    if api.startswith("assig_"):
        # 赋值语句变异点 assig_<api>__c<j>：被赋变量后续流入 <api> 调用，
        # src_kw 即该变量的名字——变量名命中参数表时数据流恢复参数语义
        # （如 params = [a, b] 的 src_kw='params'）；未命中一律放行。
        inner = re.sub(r"__c\d+$", "", api[len("assig_"):])
        api_info = info.get(inner)
        if api_info is None:
            cands = [k for k in info if inner.endswith("." + k)
                     or k.endswith("." + inner)]
            if cands:
                api_info = info[max(cands, key=lambda k: k.count("."))]
        kw = point.get("src_kw") or ""
        if api_info and kw and kw in api_info:
            return api_info[kw], api_info
        return None, api_info
    api_info = info.get(api)
    if api_info is None:
        # 后缀匹配：调用写法可能带别名/短名（torch.abs vs 数据集 torch.absolute 不同名）
        cands = [k for k in info if api.endswith("." + k) or k.endswith("." + api)]
        # 取组件数最多的候选（最长匹配）
        if cands:
            api_info = info[max(cands, key=lambda k: k.count("."))]
    if not api_info:
        return None, api_info
    kw = point.get("src_kw") or ""
    if kw and kw in api_info:
        return api_info[kw], api_info
    # 位置实参：extract 的 param 顺序即签名顺序
    idx = point.get("src_index")
    if isinstance(idx, int) and idx >= 0:
        names = [p for p in api_info if p != "params" or idx == 0]
        ordered = list(api_info.keys())
        if idx < len(ordered):
            return api_info[ordered[idx]], api_info
    return None, api_info


def _type_class_of_expected(entry):
    """期望类型串 -> 'num'|'bool'|'str'|'struct'|'any'（any=不过滤）。

    注意分类顺序：结构标记先行（"Iterable[Dict[str, Any]]" 含 "str"/"Any"
    子串，若先判原子类会被污染），any/object 仅全字匹配。
    """
    s = (entry or "").lower().strip()
    if not s:
        return "any"
    if s in ("any", "typing.any", "object", "typing.object"):
        return "any"
    if any(t in s for t in ("tensor", "iterable", "list", "tuple", "dict",
                            "mapping", "sequence", "collection", "module",
                            "callable", "array")):
        return "struct"
    if "dtype" in s or "device" in s:
        return "any"
    if "bool" in s:
        return "bool"
    if "str" in s:
        return "str"
    if "float" in s or "int" in s or "number" in s:
        return "num"
    return "any"          # 未知类型不过滤（宁勿滥）


def _value_class(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    if isinstance(v, (list, tuple)):
        return "iter"
    if isinstance(v, dict):
        return "dict"
    return "other"


def _strip_optional(entry):
    s = (entry or "").strip()
    low = s.lower()
    if low.startswith("optional[") and s.endswith("]"):
        return s[len("optional["):-1]
    return s


def _value_ok(expected_values, value):
    """类型一致性：期望类型齐全且变异值必然类型不符时返回 False。"""
    if not expected_values:
        return True
    vclass = _value_class(value)
    if vclass == "other":
        return True                       # 复合/未知值类，保守放行
    classes = {_type_class_of_expected(_strip_optional(e)) for e in expected_values}
    if "any" in classes:
        return True
    # bool 是 int 子类：期望 num 时 bool 值放行（torch 数值参数可接受 0/1）
    if classes == {"num"}:
        return vclass in ("num", "bool")
    if classes == {"bool"}:
        return vclass == "bool"
    if classes == {"str"}:
        return vclass == "str"
    # struct（Tensor/Iterable[Tensor]/object...）：str/num 灌入必错；
    # iter/dict 值再查元素（Iterable[Tensor] 填 [9.2e18] 必错）
    if vclass in ("str", "num"):
        return False
    if vclass == "bool" and "struct" in classes:
        return False
    if vclass == "iter":
        for e in expected_values:
            low = _strip_optional(e).lower()
            if low.startswith("iterable[") or low.startswith("list[") or low.startswith("tuple["):
                inner = low[low.index("[") + 1:-1]
                icls = _type_class_of_expected(inner)
                elems = value if isinstance(value, list) else list(value)
                if icls == "struct" and all(
                        isinstance(x, (int, float)) and not isinstance(x, bool)
                        or isinstance(x, str) for x in elems):
                    return False          # 数字/字符串元素灌进 Tensor 容器
        return True
    return True


def _domain_ok(default, value):
    """值域先验：default>=0 -> 拒负值（其余放行）。

    只保留有充分依据的规则：非负参数（lr/eps/weight_decay 等 default>=0）
    的负边界必错。不做"单位区间"推断——eps=7.9e16 合法而 rho=7.9e16 违规，
    区间约束是参数特异的，默认值推不出来（A/B 实测误杀合法 eps 边界）。
    """
    if default is None:
        return True
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return True
    if default >= 0 and value < 0:
        return False
    return True


# 形状/尺寸语义参数名（子串匹配，小写）。这些参数收到 2**63-1 / 7.9e16
# 量级的值只会触发巨量内存分配 -> OOM / "can't allocate"（round-1 PT 实测
# 8,224 例）。命中时用有界替代值，不直接丢弃（保留边界探测能力）。
_SHAPE_LIKE = ("shape", "size", "dim", "ndim", "rank", "num", "n_",
               "length", "len", "batch", "channel", "feature", "width",
               "height", "depth", "spatial", "grid", "strides", "pool",
               "kernel", "heads", "blocks", "tokens", "vocab")


def _shape_like(name):
    if not name:
        return False
    n = name.lower()
    return any(k in n for k in _SHAPE_LIKE)


def shape_safe(value, name):
    """形状类参数的有界取值：>=2**31 的 int 截到 1024，>=1e12 的 float 截到 1024.0。

    非形状类参数或安全值原样返回。"""
    try:
        if not _shape_like(name):
            return value
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return 1024 if value >= 2**31 or value <= -(2**31) else value
        if isinstance(value, float):
            return 1024.0 if abs(value) >= 1e12 else value
        return value
    except Exception:
        return value


def filter_targs(point, targs):
    """mutate_data 钩子：过滤必然失败的变异取值。无信息时原样返回。

    形状感知（SF_GUARD_SHAPE，默认开）：shape/size/dim 等语义参数的取值先
    经 shape_safe 截到有界值（防 2**63-1 类巨分配 OOM），再做类型/值域检查。
    """
    if not _enabled() or not targs:
        return targs
    _STATS["points_total"] += 1
    pinfo, api_info = _resolve_param(point)
    name = (point.get("src_kw") or "").strip()
    if not name and pinfo is not None:
        # 位置实参：从 src_index 恢复参数名
        idx = point.get("src_index")
        if isinstance(idx, int) and idx >= 0 and api_info:
            ordered = [p for p in api_info if p != "params" or idx == 0]
            if idx < len(ordered):
                name = ordered[idx]
    if os.environ.get("SF_GUARD_SHAPE", "1") != "0":
        targs = [shape_safe(v, name) for v in targs]
        # 截值后去重（原值 0 与截值 0 等）。值本身可能是 list（如
        # torch.tensor([1,2]) 的列表实参）——不可哈希，用 repr 作键。
        seen = set()
        dedup = []
        for v in targs:
            try:
                _k = v
                _h = hash(v)
            except TypeError:
                _k = repr(v)
            if _k in seen:
                continue
            seen.add(_k)
            dedup.append(v)
        targs = dedup
    if pinfo is None:
        _STATS["no_info"] += 1
        return targs
    expected = pinfo.get("values") or []
    default = pinfo.get("default")
    kept, dropped = [], 0
    for v in targs:
        if _value_ok(expected, v) and _domain_ok(default, v):
            kept.append(v)
        else:
            dropped += 1
    _STATS["targs_filtered"] += dropped
    _STATS["targs_kept"] += len(kept)
    if not kept:
        _STATS["points_dropped"] += 1
    return kept
