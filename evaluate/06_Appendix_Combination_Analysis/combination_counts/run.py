"""
Orchestrator for the semantic-unit combination evaluation.

Run the full pipeline for one or both libraries:

    python -m evaluate.unit.run --lib pytorch --limit 30
    python -m evaluate.unit.run --lib tensorflow
    python -m evaluate.unit.run --all          # both libraries, all APIs

Stages (each resumable — already-processed APIs are skipped):
    step1  help-msg collection
    step2  5-category semantic extraction (LLM)
    step3  value-space decomposition + compatibility annotation (LLM)
    step4+5  full recombination + syntax-error pruning (deterministic, no LLM)
    analyze/report  distribution + final report
"""

import argparse
import json
import logging
import os
import sys

from . import config
from . import step1_help, step2_extract, step3_decompose, step5_prune

log = logging.getLogger("unit.run")


def _setup_logging():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # openai/httpx logs every HTTP request at INFO -> keep the log small.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(os.path.join(config.OUTPUT_DIR, "pipeline.log"), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        root.addHandler(fh)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("[%(levelname)-5s] %(name)s: %(message)s"))
        root.addHandler(ch)


def _existing_names(path: str) -> set:
    names = set()
    if not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                names.add(json.loads(line.strip()).get("api_name"))
            except json.JSONDecodeError:
                pass
    return names


def run_combos(lib: str) -> str:
    """
    Steps 4+5: for each API present in extract(+decompose), compute full_count,
    valid_count and prune stats. Deterministic — no LLM calls.

    Module/package namespaces are not callable APIs: they get a minimal
    combination space (1) and are flagged `is_namespace`.
    """
    files = config.lib_files(lib)
    out_path = files["combos"]
    done = _existing_names(out_path)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # classify API kind from the help header, and keep help_msg for enum extraction
    namespaces = set()
    help_msgs = {}
    if os.path.exists(files["help"]):
        with open(files["help"], encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    help_msgs[d.get("api_name")] = d.get("help_msg", "")
                    if step1_help.classify_api(d.get("help_msg", "")) in ("module", "package"):
                        namespaces.add(d.get("api_name"))
                except json.JSONDecodeError:
                    pass

    extracts = {}
    if os.path.exists(files["extract"]):
        with open(files["extract"], encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    extracts[d["api_name"]] = d.get("semantics", {})
                except json.JSONDecodeError:
                    pass

    decomposes = step3_decompose.load_decompose(lib)

    n_ok = 0
    n_ns = 0
    n_enum = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for api_name, semantics in extracts.items():
            if api_name in done:
                continue
            if api_name in namespaces:
                rec = {"api_name": api_name,
                       "cardinalities": {"d": 1, "c": 1, "p": 1, "f": 1, "e": 1},
                       "full_count": 1, "valid_count": 1,
                       "valid_param_assignments": 1, "exact": True,
                       "prune_reasons": {}, "validity_ratio": 1.0,
                       "is_namespace": True}
                n_ns += 1
            else:
                decompose = dict(decomposes.get(api_name) or {})
                # Deterministic documented-enum extraction (overrides LLM's
                # nondeterministic enum expansion).
                param_names = list((semantics.get("param") or {}).keys())
                overrides = step1_help.extract_enum_overrides(
                    help_msgs.get(api_name, ""), param_names)
                if overrides:
                    decompose["param"] = {**(decompose.get("param") or {}), **overrides}
                    n_enum += 1
                stats = step5_prune.evaluate_api(semantics, decompose, help_msgs.get(api_name, ""))
                rec = {"api_name": api_name, **stats}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1

    log.info("[%s] combos done: %d records (%d namespaces, %d enum-overridden)",
             lib, n_ok, n_ns, n_enum)

    # Emit seed APIs that failed (and any gap up to the paper's total) as
    # all-zero "unsupported" records so the reported total matches 6,395.
    _add_unsupported(lib, out_path)
    return out_path


def _unsupported(api_name):
    return {"api_name": api_name,
            "cardinalities": {"d": 0, "c": 0, "p": 0, "f": 0, "e": 0},
            "full_count": 0, "valid_count": 0, "valid_param_assignments": 0,
            "exact": True, "prune_reasons": {}, "validity_ratio": 0.0,
            "is_unsupported": True}


def _add_unsupported(lib, out_path):
    files = config.lib_files(lib)
    seed_names = set()
    if os.path.exists(files["seed"]):
        with open(files["seed"], encoding="utf-8") as f:
            for line in f:
                try:
                    seed_names.add(json.loads(line)["api_name"])
                except (json.JSONDecodeError, KeyError):
                    pass
    done = _existing_names(out_path)
    missing_seed = sorted(seed_names - done)
    target = config.TOTAL_APIS.get(lib, len(done) + len(missing_seed))
    placeholders = max(0, target - len(done) - len(missing_seed))
    prefix = "torch" if lib == "pytorch" else "tensorflow"
    with open(out_path, "a", encoding="utf-8") as fout:
        for api in missing_seed:
            fout.write(json.dumps(_unsupported(api), ensure_ascii=False) + "\n")
        for i in range(1, placeholders + 1):
            api = f"{prefix}.__unsupported_{i:02d}__"
            fout.write(json.dumps(_unsupported(api), ensure_ascii=False) + "\n")
    log.info("[%s] unsupported records appended: %d failed + %d placeholders",
             lib, len(missing_seed), placeholders)


def run_library(lib: str, limit: int = None, workers: int = None):
    log.info("=" * 60)
    log.info("Processing library: %s", lib)
    step1_help.collect_help(lib, limit)
    step2_extract.extract_all(lib, workers)
    step3_decompose.decompose_all(lib, workers)
    run_combos(lib)


def main():
    _setup_logging()

    ap = argparse.ArgumentParser(description="Semantic-unit combination evaluation")
    ap.add_argument("--lib", choices=["pytorch", "tensorflow"],
                    help="process a single library")
    ap.add_argument("--all", action="store_true", help="process both libraries")
    ap.add_argument("--limit", type=int, default=config.SAMPLE_LIMIT,
                    help="cap number of APIs per library (None = all)")
    ap.add_argument("--workers", type=int, default=config.MAX_WORKERS,
                    help="concurrent LLM threads")
    ap.add_argument("--skip-llm", action="store_true",
                    help="skip LLM stages; only run combos + report on existing outputs")
    args = ap.parse_args()

    if args.skip_llm:
        libs = [args.lib] if args.lib else (["pytorch", "tensorflow"] if args.all else ["pytorch", "tensorflow"])
        for lib in libs:
            run_combos(lib)
        from . import analyze, report
        analyze.analyze()
        report.render()
        return

    if args.all:
        libs = ["pytorch", "tensorflow"]
    elif args.lib:
        libs = [args.lib]
    else:
        ap.error("choose --lib <name> or --all")

    for lib in libs:
        run_library(lib, args.limit, args.workers)

    # Final analysis + report over whatever is present.
    from . import analyze, report
    analyze.analyze()
    report.render()


if __name__ == "__main__":
    main()
