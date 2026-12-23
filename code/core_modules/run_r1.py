"""
r1 运行驱动：对 pytorch / tensorflow 各取 seed 前 10 个 API，
跑通完整管线并把所有中间结果落到 /path/to/work/2026/SF/r1：

    r1/<lib>/seed.jsonl        seed 切片（前 10 API）
    r1/<lib>/help.jsonl        文档切片
    r1/<lib>/extract.jsonl     语义提取切片（unit 参考；LLM 不可达时）
    r1/<lib>/decompose.jsonl   语义分解切片（unit 参考；LLM 不可达时）
    r1/<lib>/combos.jsonl      全组合+语法剪枝计数（本管线重新计算）
    r1/<lib>/partition.jsonl   参数划分（有效赋值 x 功能场景）
    r1/<lib>/seeds/            每条划分一份测试代码（LLM 或确定性回退）
    r1/<lib>/mutated_codes_<lib>/  AST 变异变体
    r1/<lib>/fuzz_results/     success/runerror/runcrash/timeout 记录
    r1/run_summary.md          各阶段汇总 + 与 unit combos 的一致性核对

用法: python3 run_r1.py [N]   （默认 N=10）
"""

import json
import os
import shutil
import sys
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

R1 = "/path/to/work/2026/SF/r1"
UNIT_OUT = "/path/to/work/2025/SF/evaluate/unit/output"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

# ---------------------------------------------------------------------------
# 1) 重定向 config 路径到 r1（须在导入各阶段模块之前）
# ---------------------------------------------------------------------------
import config

UNIT_SEEDS = {"pytorch": config.PT_SEED, "tensorflow": config.TF_SEED}

LIBS = (("pytorch", "pt"), ("tensorflow", "tf"))
for _lib, _prefix in LIBS:
    _d = os.path.join(R1, _lib)
    os.makedirs(_d, exist_ok=True)
    setattr(config, f"{_prefix.upper()}_SEED", os.path.join(_d, "seed.jsonl"))
    setattr(config, f"{_prefix.upper()}_HELP", os.path.join(_d, "help.jsonl"))
    setattr(config, f"{_prefix.upper()}_EXTRACT", os.path.join(_d, "extract.jsonl"))
    setattr(config, f"{_prefix.upper()}_DECOMPOSE", os.path.join(_d, "decompose.jsonl"))
    setattr(config, f"{_prefix.upper()}_COMBOS", os.path.join(_d, "combos.jsonl"))
    setattr(config, f"{_prefix.upper()}_PARTITION", os.path.join(_d, "partition.jsonl"))
config.TOTAL_APIS = {}                 # 切片运行：不追加 unsupported 占位
config.MAX_PARTITIONS_PER_API = 8      # 限制单 API 划分数，控制变体规模

import run as run_mod
import partition
import generate
import mutation_utils
import main as fuzz_main
from global_config import chat_endpoint, global_config


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 2) 切片：seed 前 N 个 API 的 help / extract / decompose
# ---------------------------------------------------------------------------
def slice_lib(lib, prefix):
    d = os.path.join(R1, lib)
    seed_recs = read_jsonl(UNIT_SEEDS[lib])[:N]
    api_names = [r["api_name"] for r in seed_recs]
    name_set = set(api_names)

    unit = {}
    for kind, fname in (("help", f"{prefix}_help.jsonl"),
                        ("extract", f"{prefix}_extract.jsonl"),
                        ("decompose", f"{prefix}_decompose.jsonl")):
        m = {}
        for rec in read_jsonl(os.path.join(UNIT_OUT, fname)):
            name = rec.get("api_name")
            if name in name_set and name not in m:
                m[name] = rec
        unit[kind] = m

    write_jsonl(os.path.join(d, "seed.jsonl"), seed_recs)
    write_jsonl(os.path.join(d, "help.jsonl"),
                [unit["help"][n] for n in api_names if n in unit["help"]])
    write_jsonl(os.path.join(d, "extract.jsonl"),
                [unit["extract"][n] for n in api_names if n in unit["extract"]])
    write_jsonl(os.path.join(d, "decompose.jsonl"),
                [unit["decompose"][n] for n in api_names if n in unit["decompose"]])
    with open(os.path.join(d, "apis.json"), "w", encoding="utf-8") as f:
        json.dump({"lib": lib, "apis": api_names,
                   "have_help": sorted(unit["help"]),
                   "have_extract": sorted(unit["extract"]),
                   "have_decompose": sorted(unit["decompose"])},
                  f, ensure_ascii=False, indent=2)
    return seed_recs, api_names


# ---------------------------------------------------------------------------
# 3) LLM 探活（不可达时走确定性回退）
# ---------------------------------------------------------------------------
def llm_alive():
    try:
        r = chat_endpoint("qwen_80b", [{"role": "user", "content": "ping"}],
                          timeout=8)
        return bool(r and r.strip())
    except Exception:
        return False


def _literal(value: str) -> str:
    """按取值类型确定性映射为字面量（供合成片段使用）。"""
    v = (value or "").strip().lower()
    if v in ("bool", "bool:true", "bool:false"):
        return "True"
    if "float" in v or "double" in v:
        return "0.5"
    if v.startswith("int") or v in ("long", "short", "number"):
        return "3"
    if v.startswith("str") or v in ("string", "dtype"):
        return '"sample"'
    return "[1.0, 2.0]"                      # Tensor / list / 默认兜底


def _safe_name(name: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    if not out or out[0].isdigit():
        out = "p_" + out
    return out or "p"


def _synth_code(api: str, combo: dict) -> str:
    """无 seed init_code 时的确定性片段：按组合取值逐参数赋字面量
    （为 ApiCallTransformer 提供变异点，且可直接执行）。"""
    lines = [f"# {api} | 组合: {json.dumps(combo, ensure_ascii=False)}"]
    for k, v in combo.items():
        if k == "api_interaction" or v == "默认":
            continue
        lines.append(f"{_safe_name(k)} = {_literal(v)}")
    return "\n".join(lines) + "\n"


def fallback_generate(lib, api_names, seed_init_codes):
    """确定性回退：每条参数划分写一份代码 = seed init_code（缺失时按
    组合类型合成）+ 组合头注释。"""
    seeds_dir = os.path.join(R1, lib, "seeds")
    generate.RESULT_DIR = seeds_dir          # 与 generate.save_code 口径一致
    partitions = partition.load_partitions(lib)
    init_by_api = dict(seed_init_codes)
    n_files = 0
    for rec in partitions:
        api = rec["api_name"]
        init_code = init_by_api.get(api) or ""
        api_dir = os.path.join(seeds_dir, api)
        os.makedirs(api_dir, exist_ok=True)
        for i, combo in enumerate(rec.get("param_partitions") or []):
            header = (f"# {api} | 组合 {i + 1}: "
                      f"{json.dumps(combo, ensure_ascii=False)}\n")
            body = init_code if init_code.strip() else _synth_code(api, combo)
            path = os.path.join(api_dir, f"{api.replace('.', '_')}_{i}.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(header + body)
            n_files += 1
    return seeds_dir, n_files


# ---------------------------------------------------------------------------
# 4) 变异测试（DLF_LLM_old 方法）
# ---------------------------------------------------------------------------
def run_mutation(lib):
    global_config.lib_name = lib
    lib_dir = os.path.join(R1, lib)
    fuzz_res = os.path.join(lib_dir, "fuzz_results")
    os.makedirs(fuzz_res, exist_ok=True)
    global_config.fuzz_result = fuzz_res
    global_config.output_dir = os.path.join(lib_dir, f"mutated_codes_{lib}")
    mutation_utils.RESULT_DIR = fuzz_res     # mutation_utils 的模块级常量

    from mutation_counter import MutationCounter
    MutationCounter.get_instance().reset()

    seeds_dir = os.path.join(lib_dir, "seeds")
    n_mutants = 0
    t0 = time.time()
    for base, _, fns in os.walk(seeds_dir):
        for j, fn in enumerate(sorted(fns)):
            if not fn.endswith(".py"):
                continue
            path = os.path.join(base, fn)
            api = os.path.basename(base)      # seeds/<api_name>/<file>.py
            # 同一 API 的多个组合共用变异输出目录会按 <idx>_<i>.py 相互覆盖，
            # 这里给每个组合唯一键，保证变体与执行记录一一对应
            api_key = f"{api}__c{j}"
            code = open(path, encoding="utf-8").read()
            fuzz_main.apiFuzz(api_key, code, lib_dir)
    # 融合模式为异步提交，等全部执行完再统计
    import fused_fuzz
    fused_fuzz.wait_all()
    # 统计变体数与执行结果（__fused__.py 是融合测试代码，不计变体）
    mut_root = os.path.join(lib_dir, f"mutated_codes_{lib}")
    for base, _, fns in os.walk(mut_root):
        n_mutants += sum(1 for fn in fns
                         if fn.endswith(".py") and fn != "__fused__.py")
    results = {}
    for cat in ("success", "runerror", "runcrash", "timeout"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        results[cat] = (sum(1 for _ in open(p, encoding="utf-8"))
                        if os.path.exists(p) else 0)
    return {"mutants": n_mutants, "results": results,
            "counter": MutationCounter.get_instance().get_count(),
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 5) 与 unit combos 的一致性核对
# ---------------------------------------------------------------------------
def check_against_unit(lib, prefix, api_names):
    unit = {}
    for rec in read_jsonl(os.path.join(UNIT_OUT, f"{prefix}_combos.jsonl")):
        if rec.get("api_name") in api_names:
            unit[rec["api_name"]] = rec
    ours = {r["api_name"]: r for r in read_jsonl(os.path.join(R1, lib, "combos.jsonl"))}
    same, diff = 0, []
    for n in api_names:
        a, b = ours.get(n), unit.get(n)
        if not a or not b:
            diff.append((n, "missing", a is None, b is None))
        elif (a["full_count"], a["valid_count"]) == (b["full_count"], b["valid_count"]):
            same += 1
        else:
            diff.append((n, (a["full_count"], a["valid_count"]),
                         (b["full_count"], b["valid_count"])))
    return same, diff


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main_r1():
    t0 = time.time()
    shutil.rmtree(os.path.join(R1, "pytorch"), ignore_errors=True)
    shutil.rmtree(os.path.join(R1, "tensorflow"), ignore_errors=True)
    for _lib, _p in LIBS:
        os.makedirs(os.path.join(R1, _lib), exist_ok=True)

    use_llm = llm_alive()
    summary = {"N": N, "llm": use_llm, "libs": {}}
    print(f"[r1] LLM 端点可用: {use_llm}")

    for lib, prefix in LIBS:
        print(f"\n========== {lib} ==========")
        info = {}
        seed_recs, api_names = slice_lib(lib, prefix)
        info["apis"] = api_names
        info["have_extract"] = len(read_jsonl(os.path.join(R1, lib, "extract.jsonl")))
        print(f"[slice] 前 {len(api_names)} 个 API, 有 extract 的 {info['have_extract']} 个")

        run_mod.run_combos(lib)
        combos = read_jsonl(os.path.join(R1, lib, "combos.jsonl"))
        info["combos_records"] = len(combos)
        info["full_sum"] = sum(r["full_count"] for r in combos)
        info["valid_sum"] = sum(r["valid_count"] for r in combos)
        print(f"[combos] {len(combos)} 条记录, C_full 总和 {info['full_sum']}, "
              f"U 总和 {info['valid_sum']}")

        partition.build_partitions(lib, gen_init_code=use_llm)
        parts = partition.load_partitions(lib)
        info["partition_records"] = len(parts)
        info["partitions"] = sum(len(r.get("param_partitions") or []) for r in parts)
        print(f"[partition] {len(parts)} 条记录, 共 {info['partitions']} 条参数划分")

        seed_init = {r["api_name"]: (r.get("init_code") or "") for r in seed_recs}
        if use_llm:
            generate.RESULT_DIR = os.path.join(R1, lib, "seeds")
            generate.STATUS_FILE = os.path.join(R1, lib, "seeds", "fuzz_status.json")
            seeds_dir = generate.generate_all(lib)
            n_files = sum(1 for b, _, fns in os.walk(seeds_dir)
                          for fn in fns if fn.endswith(".py"))
        else:
            seeds_dir, n_files = fallback_generate(lib, api_names, seed_init)
        info["seed_files"] = n_files
        print(f"[generate] {n_files} 个种子代码文件 -> {seeds_dir}")

        info["mutation"] = run_mutation(lib)
        print(f"[mutation] 变体 {info['mutation']['mutants']} 个, "
              f"执行 {info['mutation']['results']}, "
              f"耗时 {info['mutation']['seconds']}s")

        same, diff = check_against_unit(lib, prefix, api_names)
        info["unit_consistency"] = {"same": same, "total": len(api_names),
                                    "diff": [list(map(str, d)) for d in diff]}
        print(f"[核对] 与 unit combos 一致 {same}/{len(api_names)}"
              + (f", 差异: {info['unit_consistency']['diff']}" if diff else ""))
        summary["libs"][lib] = info

    summary["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(R1, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_summary_md(summary)
    print(f"\n[r1] 完成, 总耗时 {summary['total_seconds']}s, 汇总 -> "
          f"{os.path.join(R1, 'run_summary.json')} / run_summary.md")


def write_summary_md(summary):
    """把 run_summary 渲染为人类可读的 run_summary.md。"""
    lines = [f"# r1 运行汇总（每库前 {summary['N']} 个 API）", ""]
    llm_state = ("可用" if summary["llm"]
                 else "不可达（提取/分解取 unit 参考切片，代码生成为确定性回退）")
    lines.append(f"- LLM 端点：{llm_state}")
    lines.append(f"- 总耗时：{summary['total_seconds']}s")
    for lib, info in summary["libs"].items():
        m = info["mutation"]
        uc = info["unit_consistency"]
        lines += ["", f"## {lib}", "",
                  f"- API（seed 前 {len(info['apis'])} 个）："
                  f"{', '.join(f'`{a}`' for a in info['apis'])}",
                  f"- 语义提取切片：{info['have_extract']} 条",
                  f"- 全组合+语法剪枝：{info['combos_records']} 条记录，"
                  f"C_full 总和 {info['full_sum']}，U 总和 {info['valid_sum']}",
                  f"- 参数划分：{info['partition_records']} 条记录，"
                  f"共 {info['partitions']} 条划分",
                  f"- 测试代码：{info['seed_files']} 个种子文件",
                  f"- 变异测试：{m['mutants']} 个变体文件，执行记录 "
                  f"{m['results']}（计数器 {m['counter']}），耗时 {m['seconds']}s",
                  f"- 与 unit combos 一致：{uc['same']}/{uc['total']}"
                  + (f"，差异：{uc['diff']}" if uc['diff'] else "")]
    with open(os.path.join(R1, "run_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main_r1()
