"""
Execution + blinded dual-annotator classification step.

For each generated program:
  1. execute it under the target library interpreter (FreeFuzz env),
  2. for failing programs, label the root cause with two independent, blinded
     annotators (coder model + reasoning model).

Output: data/cls_{lib}_run{r}.jsonl  (one record per program, with exec + labels)
Resumable: programs already classified are skipped.

Hallucination metric (reported downstream): a program "hallucinates" if it fails
execution AND its root cause is one of the five hallucination categories.
"""

import ast
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from . import config
from . import prompts

log = logging.getLogger("new0823.cls")
if not log.handlers:
    log.setLevel(logging.DEBUG)
    fh = logging.FileHandler(os.path.join(config.NEW0823_DIR, "classify.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    log.addHandler(fh)
    ch = logging.StreamHandler(); ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)-5s] %(message)s"))
    log.addHandler(ch)

_client = None
_client_lock = threading.Lock()


def _get_client() -> OpenAI:
    global _client
    with _client_lock:
        if _client is None:
            _client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL, timeout=config.TIMEOUT)
        return _client


# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------
def execute_code(code: str) -> dict:
    """Execute a program. Fast syntax pre-check avoids subprocess for syntax errors.

    CUDA_VISIBLE_DEVICES="" forces CPU-only execution, which (a) removes the ~35 s
    GPU enumeration cost of the TensorFlow import and (b) is sufficient for detecting
    API-level hallucination (wrong API/parameter/behavior), which is device-agnostic.
    """
    if not code or not code.strip():
        return {"returncode": -1, "stdout": "", "stderr": "GENERATION_FAILED (empty code)"}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"returncode": -2, "stdout": "", "stderr": f"SyntaxError: {e.msg} (line {e.lineno})"}
    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        r = subprocess.run([config.EXEC_PYTHON, "-c", code], capture_output=True, text=True,
                           timeout=config.EXEC_TIMEOUT, env=env)
        return {"returncode": r.returncode, "stdout": r.stdout[:2000], "stderr": r.stderr[:3000]}
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "", "stderr": "TIMEOUT"}
    except Exception as e:
        return {"returncode": -1, "stdout": "", "stderr": str(e)}


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------
TYPE_MAP = {
    "1": "Version Drift", "2": "Invalid API Assumption", "3": "Semantic Mismatch",
    "4": "Non-existent Constraint", "5": "Improper Prompt", "6": "Non-hallucination",
}
_NAME_TO_TYPE = {v: k for k, v in TYPE_MAP.items()}


def _parse_label(raw: str) -> dict:
    """Parse a classifier's JSON output into {type, reason, confidence}."""
    if not raw:
        return {"type": None, "reason": "classifier_failed", "confidence": "low"}
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    try:
        obj = json.loads(cleaned)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return {"type": None, "reason": "unparsable:" + raw[:80], "confidence": "low"}
        try:
            obj = json.loads(m.group())
        except Exception:
            return {"type": None, "reason": "unparsable:" + raw[:80], "confidence": "low"}
    t = str(obj.get("type", "")).strip()
    if t in TYPE_MAP:
        name = TYPE_MAP[t]
    elif t in _NAME_TO_TYPE:
        name = t
    else:
        name = None
    return {"type": name, "reason": obj.get("reason", ""), "confidence": obj.get("confidence", "low")}


def classify_one(model: str, prompt: str, api_name: str) -> dict:
    for attempt in range(3):
        raw = _get_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            temperature=0.0,          # deterministic classification
            max_tokens=config.MAX_TOKENS_CLASSIFY,
        )
        content = raw.choices[0].message.content or ""
        label = _parse_label(content)
        if label["type"] is not None:
            return label
        time.sleep(1)
    return {"type": None, "reason": "unparsable", "confidence": "low"}


def _classify_failure(api_name, code, exec_result):
    error = exec_result.get("stderr", "")[:1500]
    if not code:
        return {"annotator_a": {"type": None, "reason": "empty"}, "annotator_b": {"type": None, "reason": "empty"}}

    # Annotator A (coder model) and B (reasoning model), both blinded.
    pa = prompts.CLASSIFY_PROMPT.format(api_name=api_name, code=code[:800], error=error)
    pb = prompts.CLASSIFY_PROMPT_B.format(api_name=api_name, code=code[:800], error=error)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(classify_one, config.ANNOTATOR_A_MODEL, pa, api_name)
        fb = pool.submit(classify_one, config.ANNOTATOR_B_MODEL, pb, api_name)
        a = fa.result(); b = fb.result()
    return {"annotator_a": a, "annotator_b": b}


# ----------------------------------------------------------------------------
# Main per-(lib, run) classifier
# ----------------------------------------------------------------------------
def classify_lib_run(lib: str, run_idx: int):
    gen_path = os.path.join(config.DATA_DIR, f"gen_{lib}_run{run_idx}.jsonl")
    out_path = os.path.join(config.DATA_DIR, f"cls_{lib}_run{run_idx}.jsonl")
    if not os.path.exists(gen_path):
        log.error(f"missing generation file: {gen_path}")
        return

    records = [json.loads(l) for l in open(gen_path) if l.strip()]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["api_name"], r["condition"], r["gen_idx"]))

    todo = [r for r in records if (r["api_name"], r["condition"], r["gen_idx"]) not in done]
    log.info(f"[{lib}/run{run_idx}] {len(records)} records, {len(done)} done, {len(todo)} todo")

    def process(rec):
        exec_result = execute_code(rec.get("code"))
        out = dict(rec)
        out["exec"] = exec_result
        if exec_result["returncode"] != 0:
            out.update(_classify_failure(rec["api_name"], rec.get("code"), exec_result))
        else:
            out["annotator_a"] = {"type": None, "reason": "success"}
            out["annotator_b"] = {"type": None, "reason": "success"}
        return out

    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = [pool.submit(process, rec) for rec in todo]
        for fut in as_completed(futures):
            out = fut.result()
            with open(out_path, "a") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                log.info(f"  [{lib}/run{run_idx}] {n}/{len(todo)} ({time.time()-t0:.0f}s)")

    log.info(f"[{lib}/run{run_idx}] done: {n} classified, {time.time()-t0:.0f}s")


def classify_all(libs, runs=None):
    runs = runs if runs is not None else list(range(config.N_RUNS))
    for lib in libs:
        for r in runs:
            classify_lib_run(lib, r)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("libs", nargs="*", default=["pt", "tf"])
    p.add_argument("--runs", type=int, nargs="*", default=None)
    args = p.parse_args()
    classify_all(args.libs, args.runs)
