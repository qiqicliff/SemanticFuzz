"""
Step 1: 帮助信息收集。

PyTorch 种子（SF/PT/pytorch_api_seed.jsonl）只存 api_name + init_code，
需要动态 import API 后调用 Python help() 获取文档；
TensorFlow 种子（SF/TF/tf_api_seed.jsonl）自带 help_msg。

输出: output/{lib}_help.jsonl — 每行一个 {"api_name", "help_msg"}。
可续跑：已出现在输出文件中的 API 会被跳过。

另含两个确定性工具（与 evaluate/unit/step1_help.py 一致）：
    classify_api            — 按 help 头部分类 function/class/module/package
    extract_enum_overrides  — 从帮助文本确定性提取文档枚举值（"one of ..."）
"""

import io
import json
import logging
import os
import re
import sys

import config

log = logging.getLogger("sf.help")

MIN_HELP_LENGTH = 40  # 丢弃明显为空/一行的占位文档


_MODULE_ALIAS = {"tf": "tensorflow", "flow": "oneflow", "jt": "jittor"}


def _import_module(api_name: str):
    """从点分路径动态导入对象（如 torch.nn.functional.relu）。

    标准数据集（MirrorFuzz CrawlerAPIs）的 TF API 名以 tf. 开头，
    动态导入时映射到真实包名 tensorflow；flow/jt 同理。
    """
    module = None
    for part in api_name.split("."):
        if module is None:
            module = __import__(_MODULE_ALIAS.get(part, part))
        else:
            try:
                module = getattr(module, part)
            except AttributeError:
                return None
    return module


def _help_message(obj) -> str:
    """把 help(obj) 的输出捕获为字符串。"""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        help(obj)
    except Exception:
        return ""
    finally:
        sys.stdout = old
    return buf.getvalue().replace("\x00", "")


def classify_api(help_msg: str) -> str:
    """
    按 help 头部对 API 分类。

    返回 "function" | "class" | "module" | "package" | "unknown" 之一。
    module/package 是*命名空间*而非可调用 API，没有自己的参数组合空间。
    """
    first = (help_msg or "").split("\n")[0].lower().strip()
    # 类别词跟在 "Help on [built-in] <kind> <name>" 里。
    m = re.search(r"help on (?:built-in )?(\w+)", first)
    if not m:
        return "unknown"
    kind = m.group(1)
    if kind in ("package", "module", "class"):
        return kind
    if kind in ("function", "method"):
        return "function"
    return "unknown"


_TYPE_NAMES = {
    "tensor", "int", "float", "str", "string", "bool", "list", "tuple",
    "number", "none", "callable", "object", "pathlike", "true", "false",
    "dtype", "array_like", "numpy.array", "sparsetensor", "sourcetensor",
    "default", "optional", "required",
}


def _quoted_values(line: str) -> list:
    """从帮助行提取双引号/单引号/反引号包裹的字面量。"""
    vals = (re.findall(r'"([^"]+)"', line)
            + re.findall(r"'([^']+)'", line)
            + re.findall(r"`([^`]+)`", line))
    # 去掉反引号包裹残留的外层引号（`` `"rgb"` ``）
    cleaned = []
    for v in vals:
        v = v.strip()
        if len(v) >= 2 and v[0] in "\"'`" and v[-1] == v[0]:
            v = v[1:-1]
        cleaned.append(v)
    return cleaned


def _is_enum_value(v: str) -> bool:
    """保留单 token 的枚举字面量（rgb、channels_first、SAME、VALID...），
    丢弃数学记号/散文（带空格、运算符）、类型名（PascalCase）、
    dtype（float32）与常见类型词。"""
    v = v.strip()
    if not v:
        return False
    # 必须是单标识符样 token（无空格/运算符/括号）
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
        return False
    if v.lower() in _TYPE_NAMES:
        return False
    if re.match(r"^[a-z]+\d+$", v):          # float32 / int64 / uint8
        return False
    if v[0].isupper() and not v.isupper():    # PascalCase 类型: Tensor
        return False
    return True


def extract_enum_overrides(help_msg: str, param_names) -> dict:
    """
    从帮助文本确定性提取文档枚举值。

    只考虑参数定义行，且只在它用 "one of ..." 给出显式枚举列表时
    （如 ``color_mode: One of "rgb", "rgba", "grayscale"``）——
    *排除* "one of the following types"（dtype 列表）。这消除了 LLM
    "是否展开枚举"的非确定性，又不捕捉数学/形状记号。

    返回 {参数名: [枚举值]}。
    """
    if not help_msg:
        return {}
    param_set = set(param_names)
    lines = help_msg.split("\n")
    def_pat = re.compile(r"^\s*\|?\s*([A-Za-z_][\w.]*)\s*(?:\([^)]*\))?\s*:\s*(.*)$")

    overrides = {}
    for line in lines:
        m = def_pat.match(line)
        if not m:
            continue
        pname = m.group(1)
        if pname not in param_set:
            continue
        rest = m.group(2)
        low = rest.lower()
        if "one of" not in low or "following types" in low:
            continue
        seen = []
        for v in _quoted_values(rest):
            if not _is_enum_value(v):
                continue
            if v not in seen:
                seen.append(v)
        if len(seen) >= 2:
            overrides[pname] = seen
    return overrides


def _existing_names(path: str) -> set:
    names = set()
    if not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                names.add(json.loads(line).get("api_name"))
            except json.JSONDecodeError:
                pass
    return names


def _iter_seed(lib: str, limit: int):
    """从种子产出 (api_name, help_msg_or_None)，上限 limit 个。"""
    files = config.lib_files(lib)
    with open(files["seed"], encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield d.get("api_name"), d.get("help_msg")


_LATEX_SPACING = re.compile(r"\\[:;,]")   # LaTeX 间距命令：纯排版，诱发模型复读


def _sanitize_help(msg: str) -> str:
    return _LATEX_SPACING.sub(" ", msg or "")


def collect_help(lib: str, limit: int = None) -> str:
    """
    为一个库构建 {lib}_help.jsonl。返回输出路径。
    """
    files = config.lib_files(lib)
    out_path = files["help"]
    done = _existing_names(out_path)
    limit = config.SAMPLE_LIMIT if limit is None else limit

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    n_new = 0
    n_skip = 0
    n_fail = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for api_name, embedded in _iter_seed(lib, limit):
            if not api_name or api_name in done:
                continue

            if embedded:
                # TF 种子自带 help_msg。
                help_msg = embedded
            else:
                # PT: import + help()。
                obj = _import_module(api_name)
                help_msg = _help_message(obj) if obj is not None else ""

            if len(help_msg.strip()) < MIN_HELP_LENGTH:
                n_fail += 1
                continue

            fout.write(json.dumps({"api_name": api_name,
                                   "help_msg": _sanitize_help(help_msg)},
                                  ensure_ascii=False) + "\n")
            fout.flush()
            n_new += 1

    log.info("[%s] help 收集完成: %d 新增, %d 已存在, %d 空/失败",
             lib, n_new, len(done), n_fail)
    return out_path


def load_help(lib: str) -> dict:
    """加载 {api_name: help_msg}。"""
    files = config.lib_files(lib)
    out = {}
    if not os.path.exists(files["help"]):
        return out
    with open(files["help"], encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                out[d["api_name"]] = d.get("help_msg", "")
            except json.JSONDecodeError:
                pass
    return out
