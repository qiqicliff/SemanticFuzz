"""
Version-aligned, cleaned API-help collection for the 4-library hallucination study.

Motivation: the original help files were collected from a *different* library
version than the one the experiment executes on (e.g. the TF help describes
`tensorflow.keras.ops.*`, which only exists in TF >= 2.16, while the execution env
has TF 2.10.0). This version mismatch inflates the "Version Drift" hallucination
category for reasons unrelated to semantic guidance. This script regenerates
`help()` from the ACTUAL execution interpreter and filters out non-existent,
deprecated, internal, and under-documented APIs so that "version drift" reflects a
genuine LLM fabrication rather than an environment artifact.

Run with the execution interpreter (FreeFuzz env has all four libraries):
    ~/.conda/envs/FreeFuzz/bin/python -m evaluate.hallucination.new0823.preprocess
"""

import contextlib
import io
import json
import os
import random
import sys

# --- config ---------------------------------------------------------------
SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CLEAN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "clean")
os.makedirs(CLEAN_DIR, exist_ok=True)

SEED = 42
N_SAMPLE = 100
MIN_HELP_LEN = 60       # drop near-empty docs
MAX_HELP_LEN = 12000    # drop pathological giant docs (cause extraction timeouts)

# Namespaces to exclude as internal/unstable (existence-checked independently).
INTERNAL_PREFIXES = {
    "tf": ["tensorflow.raw_ops.", "tensorflow.python."],
    "pt": ["torch._", "torch.cuda._", "torch.backends._"],
    "oneflow": ["oneflow._"],
    "paddle": ["paddle.base.", "paddle.fluid.", "paddle._"],
}

DEPRECATION_MARKERS = ["deprecated", "will be removed", "no longer supported",
                       "弃用", "已废弃", "deprecation warning"]


def api_name_source(lib):
    if lib == "pt":
        with open(os.path.join(SF_ROOT, "PT", "pytorch_api_seed.jsonl")) as f:
            return [json.loads(l)["api_name"] for l in f if l.strip()]
    if lib == "tf":
        with open(os.path.join(SF_ROOT, "TF", "tf_api_seed.jsonl")) as f:
            return [json.loads(l)["api_name"] for l in f if l.strip()]
    if lib == "oneflow":
        with open(os.path.join(SF_ROOT, "oneflow", "oneflow_api_list_html.csv")) as f:
            return [l.split(",")[0].strip() for l in f if l.strip() and "," in l]
    if lib == "paddle":
        with open(os.path.join(SF_ROOT, "paddle", "paddle_apis.txt")) as f:
            return [l.strip() for l in f if l.strip()]
    raise ValueError(lib)


def resolve(api_name):
    """Follow the dotted path; return the object or None if it does not exist."""
    parts = api_name.split(".")
    try:
        obj = __import__(parts[0])
    except Exception:
        return None
    for p in parts[1:]:
        try:
            obj = getattr(obj, p)
        except Exception:
            return None
    return obj


def get_help(obj):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            help(obj)
        except Exception:
            return ""
    return buf.getvalue()


def is_internal(lib, api_name):
    return any(api_name.startswith(p) for p in INTERNAL_PREFIXES.get(lib, []))


def clean_lib(lib):
    names = api_name_source(lib)
    rng = random.Random(SEED)
    rng.shuffle(names)
    out = []
    seen = set()
    for name in names:
        if name in seen or is_internal(lib, name):
            continue
        obj = resolve(name)
        if obj is None:
            continue
        help_msg = get_help(obj)
        if not (MIN_HELP_LEN <= len(help_msg) <= MAX_HELP_LEN):
            continue
        low = help_msg.lower()
        if any(m in low for m in DEPRECATION_MARKERS):
            continue
        seen.add(name)
        out.append({"api_name": name, "help_msg": help_msg})
        if len(out) >= N_SAMPLE:
            break
        if len(out) % 20 == 0:
            print(f"[{lib}] kept {len(out)}")
    out_path = os.path.join(CLEAN_DIR, f"{lib}_help.jsonl")
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{lib}] saved {len(out)} clean APIs -> {out_path}")
    return out_path


if __name__ == "__main__":
    libs = sys.argv[1:] or ["pt", "tf", "oneflow", "paddle"]
    for lib in libs:
        clean_lib(lib)
