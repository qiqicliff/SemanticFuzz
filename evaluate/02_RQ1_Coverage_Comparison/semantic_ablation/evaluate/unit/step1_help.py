"""
Step 1: help-msg collection.

PyTorch seed (SF/PT/pytorch_api_seed.jsonl) stores only `api_name` + `init_code`,
so we fetch the documentation by importing each API and calling Python's help().
TensorFlow seed (SF/TF/tf_api_seed.jsonl) already embeds `help_msg` for every API.

Output: {help}/{lib}_help.jsonl  —  one {"api_name", "help_msg"} per line.
Resumable: APIs already present in the output file are skipped.
"""

import io
import json
import logging
import os
import re
import sys

from . import config

log = logging.getLogger("unit.help")

MIN_HELP_LENGTH = 40  # drop trivially empty / one-line stubs


def _import_module(api_name: str):
    """Dynamically import an object from a dotted path (e.g. torch.nn.functional.relu)."""
    module = None
    for part in api_name.split("."):
        if module is None:
            module = __import__(part)
        else:
            try:
                module = getattr(module, part)
            except AttributeError:
                return None
    return module


def _help_message(obj) -> str:
    """Capture help(obj) output as a string."""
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
    Classify an API by its help header.

    Returns one of "function" | "class" | "module" | "package" | "unknown".
    A module/package is a *namespace*, not a callable API, so it has no
    parameter combination space of its own.
    """
    first = (help_msg or "").split("\n")[0].lower().strip()
    # The kind word follows "Help on [built-in] <kind> <name>".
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
    """Extract double-, single-, and backtick-quoted literals from a help line."""
    vals = (re.findall(r'"([^"]+)"', line)
            + re.findall(r"'([^']+)'", line)
            + re.findall(r"`([^`]+)`", line))
    # strip surrounding quotes left over from backtick-wrapped literals (`` `"rgb"` ``)
    cleaned = []
    for v in vals:
        v = v.strip()
        if len(v) >= 2 and v[0] in "\"'`" and v[-1] == v[0]:
            v = v[1:-1]
        cleaned.append(v)
    return cleaned


def _is_enum_value(v: str) -> bool:
    """Keep single-token enum literals (rgb, channels_first, SAME, VALID...),
    drop math notation/prose (spaces, operators), type names (PascalCase),
    dtypes (float32), and common type words."""
    v = v.strip()
    if not v:
        return False
    # must be a single identifier-like token (no spaces / operators / brackets)
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
        return False
    if v.lower() in _TYPE_NAMES:
        return False
    if re.match(r"^[a-z]+\d+$", v):          # float32 / int64 / uint8
        return False
    if v[0].isupper() and not v.isupper():    # PascalCase type: Tensor, ImageDataGenerator
        return False
    return True


def extract_enum_overrides(help_msg: str, param_names) -> dict:
    """
    Deterministically extract documented enum values from the help text.

    Only the parameter's definition line is considered, and only when it states
    an explicit enum list via "one of ..." (e.g. ``color_mode: One of "rgb",
    "rgba", "grayscale"``) — *excluding* "one of the following types" (dtype
    lists). This removes the LLM's nondeterministic "to expand the enum or not"
    decision without capturing math/shape notation.

    Returns {param_name: [enum values]}.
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
    """Yield (api_name, help_msg_or_None) from the seed, capped at `limit`."""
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


def collect_help(lib: str, limit: int = None) -> str:
    """
    Build {lib}_help.jsonl for one library. Returns the output path.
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
                # TF seed already carries help_msg.
                help_msg = embedded
            else:
                # PT: import + help().
                obj = _import_module(api_name)
                help_msg = _help_message(obj) if obj is not None else ""

            if len(help_msg.strip()) < MIN_HELP_LENGTH:
                n_fail += 1
                continue

            fout.write(json.dumps({"api_name": api_name, "help_msg": help_msg},
                                  ensure_ascii=False) + "\n")
            fout.flush()
            n_new += 1

    log.info("[%s] help collected: %d new, %d already, %d empty/failed",
             lib, n_new, len(done), n_fail)
    return out_path
