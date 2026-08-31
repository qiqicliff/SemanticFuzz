"""
Generation step of the controlled hallucination experiment.

For each library and each replicate run, generate matched programs under three
conditions (semantic / direct / zeroshot). Semantic decomposition is performed
once per API (parallel, cached) and reused across runs; only generation sampling
(temperature + seed lattice) varies across runs, which is what per-run variance
quantifies.

Output: data/gen_{lib}_run{r}.jsonl  (one record per generated program)
Resumable: (api_name, condition, gen_idx) already present are skipped.
"""

import json
import logging
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from . import config
from . import prompts

SF_ROOT = config.SF_ROOT
sys.path.insert(0, SF_ROOT)
from evaluate.semantic_eval import recombine_semantics  # noqa: E402

log = logging.getLogger("new0823.gen")
if not log.handlers:
    log.setLevel(logging.DEBUG)
    fh = logging.FileHandler(os.path.join(config.NEW0823_DIR, "generate.log"), encoding="utf-8")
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


def llm_generate(model: str, messages: list, seed: int, max_tokens: int, timeout: int = 120) -> str:
    """Single generation call with explicit seed + temperature."""
    for attempt in range(3):
        try:
            r = _get_client().chat.completions.create(
                model=model, messages=messages, stream=False,
                temperature=config.TEMPERATURE, seed=seed, max_tokens=max_tokens, timeout=timeout,
            )
            return r.choices[0].message.content or ""
        except Exception as e:
            log.warning(f"LLM call failed (attempt {attempt+1}/3): {e}")
            time.sleep(2 * (attempt + 1))
    return ""


def _extract_code(raw: str) -> str:
    if not raw:
        return ""
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    if m:
        return m[-1].strip()
    return raw.replace("```python", "").replace("```", "").strip()


# ----------------------------------------------------------------------------
# Help-file loading + deterministic API ordering
# ----------------------------------------------------------------------------
def load_apis(lib: str) -> list:
    with open(config.HELP_FILES[lib]) as f:
        apis = [json.loads(l) for l in f if l.strip()]
    rng = random.Random(config.API_SEED)
    rng.shuffle(apis)
    return apis


# ----------------------------------------------------------------------------
# Semantic extraction (parallel, cached)
# ----------------------------------------------------------------------------
def _extract_semantics_robust(api_name: str, help_msg: str) -> dict:
    import re as _re
    system = "你是一个精确的文档结构提取器。将API文档内容填入固定的JSON模板。只填文档明确写的内容。"
    prompt = prompts.EXTRACT_PROMPT.format(help_msg=help_msg)
    for attempt in range(3):
        try:
            r = _get_client().chat.completions.create(
                model=config.EXTRACT_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                stream=False, temperature=0.0, seed=config.BASE_SEED,
                max_tokens=config.MAX_TOKENS_EXTRACT, timeout=180,
            )
            raw = r.choices[0].message.content or ""
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = _re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", cleaned.strip())
            try:
                return json.loads(cleaned)
            except Exception:
                m = _re.search(r"\{.*\}", cleaned, _re.DOTALL)
                if m:
                    try:
                        return json.loads(_re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", m.group()))
                    except Exception:
                        pass
        except Exception as e:
            log.warning(f"extract failed ({api_name}, attempt {attempt+1}/3): {e}")
            time.sleep(3)
    return None


def _load_semantics_cache(cache_path: str) -> dict:
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["api_name"]] = rec
    return cache


def extract_all(lib: str, apis: list) -> dict:
    """Extract semantics for all APIs (parallel), caching to data/{lib}_semantics.jsonl."""
    cache_path = os.path.join(config.DATA_DIR, f"{lib}_semantics.jsonl")
    cache = _load_semantics_cache(cache_path)

    todo = [(a["api_name"], a["help_msg"]) for a in apis if a["api_name"] not in cache]
    log.info(f"[{lib}] extract: {len(cache)} cached, {len(todo)} todo")

    lock = threading.Lock()

    def work(item):
        name, help_msg = item
        semantics = _extract_semantics_robust(name, help_msg)
        combos = []
        if semantics:
            for k in ["definition", "syntax_constraint", "param", "functionality", "example"]:
                semantics.setdefault(k, "" if k in ("definition", "syntax_constraint") else ({} if k == "param" else []))
            combos = recombine_semantics(semantics)
        rec = {"api_name": name, "semantics": semantics, "combos": combos}
        with lock:
            with open(cache_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return name, rec

    t0 = time.time()
    n = 0
    if todo:
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            for fut in as_completed([pool.submit(work, t) for t in todo]):
                fut.result()
                n += 1
                if n % 10 == 0:
                    log.info(f"  [{lib}] extracted {n}/{len(todo)} ({time.time()-t0:.0f}s)")

    cache = _load_semantics_cache(cache_path)
    return cache


# ----------------------------------------------------------------------------
# Generation task construction + parallel execution
# ----------------------------------------------------------------------------
def _build_tasks(lib, apis, sem_cache, run_idx, run_seed):
    """Flatten all generation tasks for a (lib, run)."""
    tasks = []
    for i, api_doc in enumerate(apis):
        api_name = api_doc["api_name"]
        help_msg = api_doc["help_msg"]
        rec = sem_cache.get(api_name)
        combos = (rec or {}).get("combos") or []
        k = len(combos) if combos else 1

        # semantic condition (requires successful decomposition) — raw doc + decomposed semantics
        for gi, combo in enumerate(combos):
            prompt = prompts.build_semantic_prompt(api_name, combo, help_msg)
            tasks.append({"api_name": api_name, "condition": "semantic", "gen_idx": gi,
                          "seed": run_seed + gi, "prompt": prompt})

        # direct condition (raw doc, no decomposition) — matched K
        d_prompt = prompts.build_direct_prompt(api_name, help_msg)
        for gi in range(k):
            tasks.append({"api_name": api_name, "condition": "direct", "gen_idx": gi,
                          "seed": run_seed + gi, "prompt": d_prompt})

        # zeroshot condition — first SUBSET_Z APIs
        if i < config.SUBSET_Z:
            z_prompt = prompts.build_zeroshot_prompt(api_name)
            for gi in range(k):
                tasks.append({"api_name": api_name, "condition": "zeroshot", "gen_idx": gi,
                              "seed": run_seed + gi, "prompt": z_prompt})
    return tasks


def generate_lib_run(lib: str, run_idx: int):
    out_path = os.path.join(config.DATA_DIR, f"gen_{lib}_run{run_idx}.jsonl")
    run_seed = config.RUN_SEEDS[run_idx]

    apis = load_apis(lib)
    sem_cache = extract_all(lib, apis)
    tasks = _build_tasks(lib, apis, sem_cache, run_idx, run_seed)

    # resume: skip (api_name, condition, gen_idx) already written
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["api_name"], r["condition"], r["gen_idx"]))
    todo = [t for t in tasks if (t["api_name"], t["condition"], t["gen_idx"]) not in done]

    log.info(f"[{lib}/run{run_idx}] seed={run_seed}, {len(tasks)} tasks, {len(done)} done, {len(todo)} todo")

    lock = threading.Lock()
    t0 = time.time()
    n = 0

    def work(t):
        code = _extract_code(llm_generate(config.GEN_MODEL,
                                          [{"role": "user", "content": t["prompt"]}],
                                          t["seed"], config.MAX_TOKENS_GEN))
        return {"library": lib, "run": run_idx, "api_name": t["api_name"],
                "condition": t["condition"], "gen_idx": t["gen_idx"],
                "code": code, "prompt": t["prompt"], "seed": t["seed"]}

    if todo:
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            futures = [pool.submit(work, t) for t in todo]
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    with open(out_path, "a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                if n % 50 == 0:
                    log.info(f"  [{lib}/run{run_idx}] {n}/{len(todo)} ({time.time()-t0:.0f}s)")

    log.info(f"[{lib}/run{run_idx}] done: {n} programs, {time.time()-t0:.0f}s")


def generate_all(libs, runs=None):
    runs = runs if runs is not None else list(range(config.N_RUNS))
    for lib in libs:
        for r in runs:
            generate_lib_run(lib, r)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("libs", nargs="*", default=["pt", "tf"])
    p.add_argument("--runs", type=int, nargs="*", default=None)
    args = p.parse_args()
    generate_all(args.libs, args.runs)
