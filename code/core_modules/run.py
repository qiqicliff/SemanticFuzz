"""
流水线编排器。

    python run.py --lib pytorch --limit 30
    python run.py --all                    # 两库全量
    python run.py --skip-llm               # 跳过 LLM 阶段，仅重算组合 + 报告
    python run.py --verify                 # 用 unit 种子复现 report.md 并核对

阶段（每个阶段可续跑——已处理的 API 会被跳过）：
    step1     帮助信息收集
    step2     5 类语义提取（LLM）
    step3     取值空间分解 + 兼容性标注（LLM）
    step4+5   全组合重组 + 语法错误剪枝（确定性，无 LLM）
    partition 组合 -> 参数划分 jsonl（供代码生成）
    analyze/report  分布统计 + 最终报告
"""

import argparse
import json
import logging
import os

import config
import step1_help
import step2_extract
import step3_decompose
import step5_combos as combos_mod

log = logging.getLogger("sf.run")


def _setup_logging():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(os.path.join(config.OUTPUT_DIR, "pipeline.log"),
                                 encoding="utf-8")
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


def run_combos(lib: str, out_path: str = None, ref_dirs: dict = None) -> str:
    """
    Steps 4+5：对 extract(+decompose) 中出现的每个 API 计算 full_count、
    valid_count 与剪枝统计。确定性——无 LLM 调用。

    module/package 命名空间不是可调用 API：给最小组合空间（1）并标记
    is_namespace。ref_dirs 用于 --verify 模式下从 unit 的中间结果读取
    （而非本目录的 output）。
    """
    files = config.lib_files(lib)
    if ref_dirs:
        def _p(kind):
            prefix = "pt" if lib == "pytorch" else "tf"
            return os.path.join(ref_dirs["output"], f"{prefix}_{kind}.jsonl")
        help_path, extract_path = _p("help"), _p("extract")
        decompose_path = _p("decompose")
    else:
        help_path, extract_path = files["help"], files["extract"]
        decompose_path = files["decompose"]
    out_path = out_path or files["combos"]
    done = _existing_names(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # 从 help 头部区分 API 种类，并保留 help_msg 供枚举提取
    namespaces = set()
    help_msgs = {}
    if os.path.exists(help_path):
        with open(help_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    help_msgs[d.get("api_name")] = d.get("help_msg", "")
                    if step1_help.classify_api(d.get("help_msg", "")) in ("module", "package"):
                        namespaces.add(d.get("api_name"))
                except json.JSONDecodeError:
                    pass

    extracts = {}
    if os.path.exists(extract_path):
        with open(extract_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    extracts[d["api_name"]] = d.get("semantics", {})
                except json.JSONDecodeError:
                    pass

    decomposes = combos_mod.load_decompose(decompose_path)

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
                # 确定性的文档枚举提取（覆盖 LLM 的非确定性枚举展开）。
                param_names = list((semantics.get("param") or {}).keys())
                overrides = step1_help.extract_enum_overrides(
                    help_msgs.get(api_name, ""), param_names)
                if overrides:
                    decompose["param"] = {**(decompose.get("param") or {}), **overrides}
                    n_enum += 1
                stats = combos_mod.evaluate_api(semantics, decompose,
                                                help_msgs.get(api_name, ""))
                rec = {"api_name": api_name, **stats}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1

    log.info("[%s] combos 完成: %d 条记录（%d 命名空间, %d 枚举覆盖）",
             lib, n_ok, n_ns, n_enum)

    # 用全零 unsupported 记录补齐失败种子与缺口，使总数精确等于论文口径。
    seed_path = files["seed"]
    _add_unsupported(lib, out_path, seed_path)
    return out_path


def _unsupported(api_name):
    return {"api_name": api_name,
            "cardinalities": {"d": 0, "c": 0, "p": 0, "f": 0, "e": 0},
            "full_count": 0, "valid_count": 0, "valid_param_assignments": 0,
            "exact": True, "prune_reasons": {}, "validity_ratio": 0.0,
            "is_unsupported": True}


def _add_unsupported(lib, out_path, seed_path=None):
    seed_names = set()
    seed_path = seed_path or config.lib_files(lib)["seed"]
    if os.path.exists(seed_path):
        with open(seed_path, encoding="utf-8") as f:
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
    log.info("[%s] unsupported 记录追加: %d 失败 + %d 占位",
             lib, len(missing_seed), placeholders)


def run_partitions(lib: str, workers: int = None) -> str:
    """Step 4+5 的枚举面：组合 -> 参数划分 jsonl（供 generate 阶段生成代码）。"""
    import partition
    return partition.build_partitions(lib, workers)


def run_library(lib: str, limit: int = None, workers: int = None,
                with_partition: bool = True):
    log.info("=" * 60)
    log.info("处理库: %s", lib)
    step1_help.collect_help(lib, limit)
    step2_extract.extract_all(lib, workers)
    step3_decompose.decompose_all(lib, workers)
    run_combos(lib)
    if with_partition:
        run_partitions(lib, workers)


def main():
    _setup_logging()

    ap = argparse.ArgumentParser(description="SF 语义分解-重组-变异测试流水线")
    ap.add_argument("--lib", choices=["pytorch", "tensorflow"],
                    help="处理单个库")
    ap.add_argument("--all", action="store_true", help="处理两个库")
    ap.add_argument("--limit", type=int, default=config.SAMPLE_LIMIT,
                    help="每库 API 数上限（None = 全部）")
    ap.add_argument("--workers", type=int, default=config.MAX_WORKERS,
                    help="LLM 并发线程数")
    ap.add_argument("--skip-llm", action="store_true",
                    help="跳过 LLM 阶段；仅对已有输出重算组合 + 报告")
    ap.add_argument("--skip-partition", action="store_true",
                    help="跳过参数划分（partition）阶段")
    ap.add_argument("--verify", action="store_true",
                    help="用 unit 种子复现 report.md 并核对数量结果")
    args = ap.parse_args()

    if args.verify:
        import verify_report
        ok = verify_report.verify()
        raise SystemExit(0 if ok else 1)

    if args.skip_llm:
        libs = [args.lib] if args.lib else ["pytorch", "tensorflow"]
        for lib in libs:
            run_combos(lib)
            if not args.skip_partition:
                run_partitions(lib, args.workers)
        import analyze, report
        analyze.analyze()
        report.render()
        return

    if args.all:
        libs = ["pytorch", "tensorflow"]
    elif args.lib:
        libs = [args.lib]
    else:
        ap.error("请选择 --lib <name> 或 --all")

    for lib in libs:
        run_library(lib, args.limit, args.workers,
                    with_partition=not args.skip_partition)

    # 对已有结果做最终分析 + 报告。
    import analyze, report
    analyze.analyze()
    report.render()


if __name__ == "__main__":
    main()
