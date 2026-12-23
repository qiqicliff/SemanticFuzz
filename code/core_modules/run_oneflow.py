"""
OneFlow 全量运行驱动：API 清单 -> help -> extract -> decompose -> 全组合
-> 参数划分 -> 测试代码生成 -> 变异测试（融合执行）-> bug 收集。

结果落盘 /path/to/work/2026/SF/r1/oneflow：
    seed.jsonl / help.jsonl / extract.jsonl / decompose.jsonl
    combos.jsonl / partition.jsonl / seeds/ / mutated_codes_oneflow/
    fuzz_results/（success/runerror/runcrash/timeout）
    bugs/（retcode 非 -1/1/0 的 bug：bugs.jsonl + bug 代码副本 + README.md）
    run_summary.md / run_summary.json

各阶段可续跑（help/extract/decompose/partition/generate 跳过已完成；
mutation 按 mut_done.json 批次级断点）。

用法（须用含 oneflow 的解释器，即 FreeFuzz 环境）:
    /path/to/.conda/envs/FreeFuzz/bin/python run_oneflow.py [N]
    N 缺省 = 全部 API
"""

import csv
import json
import os
import re
import signal
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

R1 = "/path/to/work/2026/SF/r1"
OF_DIR = os.path.join(R1, "oneflow")
SEED_CSV = "/path/to/work/2025/SF/oneflow/oneflow_api_list_html.csv"
N = int(sys.argv[1]) if len(sys.argv) > 1 else None
LIB = "oneflow"
MUT_BATCH = 32                     # 变异阶段断点批次（提交->wait->标记）

os.makedirs(OF_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 重定向 config 到 r1/oneflow（须在调用阶段函数之前）
# ---------------------------------------------------------------------------
import config

config.OF_SEED = os.path.join(OF_DIR, "seed.jsonl")
config.OF_HELP = os.path.join(OF_DIR, "help.jsonl")
config.OF_EXTRACT = os.path.join(OF_DIR, "extract.jsonl")
config.OF_DECOMPOSE = os.path.join(OF_DIR, "decompose.jsonl")
config.OF_COMBOS = os.path.join(OF_DIR, "combos.jsonl")
config.OF_PARTITION = os.path.join(OF_DIR, "partition.jsonl")
config.TOTAL_APIS = {}             # 无论文总数口径，不补 unsupported 占位
config.MAX_PARTITIONS_PER_API = 8  # 与 r1 相同的枚举规模上限

import step1_help
import step2_extract
import step3_decompose
import run as run_mod
import partition
import generate
import main as fuzz_main
import fused_fuzz
import mutation_utils
import func_mutator
import companion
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
# 1) seed：CSV -> seed.jsonl
# ---------------------------------------------------------------------------
def build_seed():
    names, seen = [], set()
    with open(SEED_CSV, encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            name = row[0].strip()
            if name.startswith("oneflow") and name not in seen:
                seen.add(name)
                names.append(name)
    if N:
        names = names[:N]
    write_jsonl(config.OF_SEED, [{"api_name": n} for n in names])
    return names


# ---------------------------------------------------------------------------
# 2) 代码生成的确定性回退（与 run_r1 相同口径；仅为无 LLM 产物的组合补齐）
# ---------------------------------------------------------------------------
def _literal(value: str) -> str:
    v = (value or "").strip().lower()
    if v in ("bool", "bool:true", "bool:false"):
        return "True"
    if "float" in v or "double" in v:
        return "0.5"
    if v.startswith("int") or v in ("long", "short", "number"):
        return "3"
    if v.startswith("str") or v in ("string", "dtype"):
        return '"sample"'
    return "[1.0, 2.0]"


def _safe_name(name: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    if not out or out[0].isdigit():
        out = "p_" + out
    return out or "p"


def _synth_code(api: str, combo: dict) -> str:
    lines = [f"# {api} | 组合: {json.dumps(combo, ensure_ascii=False)}"]
    for k, v in combo.items():
        if k == "api_interaction" or v == "默认":
            continue
        lines.append(f"{_safe_name(k)} = {_literal(v)}")
    return "\n".join(lines) + "\n"


def fill_missing_seeds(seed_dir, seed_init_codes):
    """为 generate 阶段没有产出代码的组合写确定性片段（跳过已存在文件）。"""
    n = 0
    for rec in partition.load_partitions(LIB):
        api = rec["api_name"]
        combos = rec.get("param_partitions") or []
        for i, combo in enumerate(combos):
            path = os.path.join(seed_dir, api,
                                f"{api.replace('.', '_')}_{i}.py")
            if os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            init = seed_init_codes.get(api) or ""
            body = init if init.strip() else _synth_code(api, combo)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# {api} | 组合 {i + 1}: "
                        f"{json.dumps(combo, ensure_ascii=False)}\n" + body)
            n += 1
    return n


import ast as _ast

_COMBO_PAT = re.compile(r"^#\s*.+?\|\s*组合\s*\d+:\s*(\{.*\})\s*$", re.M)


def validate_seeds(seed_dir):
    """LLM 种子语法校验：ast.parse 失败的种子没有变异价值（apiFuzz 直接
    抛 SyntaxError），用头注释里的组合信息重建确定性片段替换。"""
    fixed = 0
    for base, _, fns in os.walk(seed_dir):
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(base, fn)
            try:
                with open(path, encoding="utf-8") as f:
                    src = f.read()
                _ast.parse(src)
                continue
            except SyntaxError:
                pass
            except Exception:
                continue
            api = os.path.basename(base)
            combo = {}
            m = _COMBO_PAT.search(src)
            if m:
                try:
                    combo = json.loads(m.group(1))
                except json.JSONDecodeError:
                    combo = {}
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# {api} | 原种子语法错误，已用确定性片段替换\n"
                        + _synth_code(api, combo))
            fixed += 1
    return fixed


# ---------------------------------------------------------------------------
# 3) 变异测试（融合执行，批次断点）
# ---------------------------------------------------------------------------
def _mut_done_path():
    return os.path.join(OF_DIR, "mut_done.json")


def run_mutation():
    global_config.lib_name = LIB
    fuzz_res = os.path.join(OF_DIR, "fuzz_results")
    os.makedirs(fuzz_res, exist_ok=True)
    global_config.fuzz_result = fuzz_res
    global_config.output_dir = os.path.join(OF_DIR, f"mutated_codes_{LIB}")
    mutation_utils.RESULT_DIR = fuzz_res

    from mutation_counter import MutationCounter
    MutationCounter.get_instance().reset()

    # 进程级看门狗：任何环节僵死（线程卡在 C 调用/信号量等）导致全局
    # 超过 15 分钟无进展时硬退出(42)，由外层 supervisor 循环断点续跑。
    fused_fuzz.start_progress_watchdog(threshold=900)

    done = {}
    if os.path.exists(_mut_done_path()):
        done = json.load(open(_mut_done_path(), encoding="utf-8"))

    seeds_dir = os.path.join(OF_DIR, "seeds")
    keys = []
    for base, _, fns in os.walk(seeds_dir):
        for j, fn in enumerate(sorted(fns)):
            if not fn.endswith(".py"):
                continue
            api = os.path.basename(base)
            keys.append((f"{api}__c{j}", os.path.join(base, fn)))
    todo = [(k, p) for k, p in keys if k not in done]

    t0 = time.time()
    gen_s = exec_s = 0.0                 # 变异生成 / 测试 loop 分开记账
    n_skipped = 0
    for b in range(0, len(todo), MUT_BATCH):
        batch = todo[b:b + MUT_BATCH]
        tg = time.time()
        for key, path in batch:
            code = open(path, encoding="utf-8").read()
            try:
                fuzz_main.apiFuzz(key, code, OF_DIR)
            except SyntaxError as e:
                n_skipped += 1
                print(f"[mutation] 种子语法错误，跳过 {key}: {e}", flush=True)
            except Exception as e:
                n_skipped += 1
                print(f"[mutation] apiFuzz 失败，跳过 {key}: {e}", flush=True)
        gen_s += time.time() - tg
        te = time.time()
        ok = fused_fuzz.wait_all()
        exec_s += time.time() - te
        mut_root_now = os.path.join(OF_DIR, f"mutated_codes_{LIB}")
        for key, _ in batch:
            d = os.path.join(mut_root_now, key.replace(".", "_"))
            # 完整完成 / 目录未产生 / 0 变体目录（mutate_data 不支持等，
            # 无 jsonl 也无未来可等）都标记完成；僵死放弃的留待断点重做
            if ok.get(d, False) or not os.path.isdir(d) \
                    or not fused_fuzz.mutant_paths(d):
                done[key] = True
        with open(_mut_done_path(), "w", encoding="utf-8") as f:
            json.dump(done, f)
        print(f"[mutation] 批次 {b // MUT_BATCH + 1}/"
              f"{(len(todo) + MUT_BATCH - 1) // MUT_BATCH} 完成 "
              f"({min(b + MUT_BATCH, len(todo))}/{len(todo)})", flush=True)
    if not todo:
        te = time.time()
        fused_fuzz.wait_all()
        exec_s += time.time() - te

    results = {"skipped_seeds": n_skipped}
    for cat in ("success", "runerror", "runcrash", "timeout"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        lines = set(open(p, encoding="utf-8").read().splitlines()) \
            if os.path.exists(p) else set()
        results[cat] = len(lines)
    n_mutants = 0
    mut_root = os.path.join(OF_DIR, f"mutated_codes_{LIB}")
    for base, _, fns in os.walk(mut_root):
        n_mutants += sum(1 for fn in fns
                         if fn.endswith(".py") and fn != "__fused__.py")
    return {"mutants": n_mutants, "seeds": len(keys), "results": results,
            "counter": MutationCounter.get_instance().get_count(),
            "gen_s": round(gen_s, 1), "exec_s": round(exec_s, 1),
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 3.5) 功能变异（变异阶段第二维度）：LLM 大胆枚举 API 功能——核心功能
#      触发路径 + 多 API 调用组合，不涉及参数取值组合（参数维度已由
#      上面的确定性边界变异覆盖）。物化到首个种子 __c0 的变异目录，
#      由 fused_fuzz 统一执行；func_done.json 批次断点续跑。
# ---------------------------------------------------------------------------
def _func_done_path():
    return os.path.join(OF_DIR, "func_done.json")


def _first_seed(seeds_dir, api):
    """该 API 的首个种子文件（排序后第一个，即 __c0）。"""
    d = os.path.join(seeds_dir, api)
    if not os.path.isdir(d):
        return None
    fns = sorted(fn for fn in os.listdir(d) if fn.endswith(".py"))
    return os.path.join(d, fns[0]) if fns else None


def run_func_mutation():
    global_config.lib_name = LIB
    fuzz_res = os.path.join(OF_DIR, "fuzz_results")
    os.makedirs(fuzz_res, exist_ok=True)
    global_config.fuzz_result = fuzz_res
    global_config.output_dir = os.path.join(OF_DIR, f"mutated_codes_{LIB}")
    mutation_utils.RESULT_DIR = fuzz_res

    fused_fuzz.start_progress_watchdog(threshold=900)

    done = {}
    if os.path.exists(_func_done_path()):
        done = json.load(open(_func_done_path(), encoding="utf-8"))

    seeds_dir = os.path.join(OF_DIR, "seeds")
    help_map = {r["api_name"]: r.get("help_msg", "")
                for r in read_jsonl(config.OF_HELP)}
    apis = sorted({os.path.basename(b)
                   for b, _, fns in os.walk(seeds_dir)
                   for fn in fns if fn.endswith(".py")})
    todo = [a for a in apis if a not in done]

    mut_root = os.path.join(OF_DIR, f"mutated_codes_{LIB}")
    t0 = time.time()
    llm_s = exec_s = 0.0                 # LLM 枚举 / 测试 loop 分开记账
    n_written = n_skipped = 0

    def _enum_one(api):
        """单 API：枚举 + 物化 + 提交融合执行（线程内）。返回物化数量。"""
        seed_path = _first_seed(seeds_dir, api)
        if not seed_path:
            return -1                     # 无种子：无可物化
        out_dir = os.path.join(mut_root, f"{api.replace('.', '_')}__c0")
        os.makedirs(out_dir, exist_ok=True)
        try:
            return func_mutator.func_mutate_api(
                api, open(seed_path, encoding="utf-8").read(),
                out_dir, fuzz_res, help_msg=help_map.get(api, ""))
        except Exception as e:
            print(f"[func] {api} 枚举失败，跳过: {e}", flush=True)
            return 0

    for b in range(0, len(todo), MUT_BATCH):
        batch = todo[b:b + MUT_BATCH]
        # 批内 LLM 枚举并行（每次枚举围绕 chat_json touch_progress），
        # 融合执行由 submit_fused 统一进池
        tg = time.time()
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as ex:
            ns = list(ex.map(_enum_one, batch))
        llm_s += time.time() - tg
        pending = []
        for api, n in zip(batch, ns):
            if n < 0:
                done[api] = True          # 无种子：直接标记
            elif n:
                n_written += n
                pending.append(api)       # 有产物 -> 等 wait_all 收口再标记
            else:
                n_skipped += 1
                done[api] = True          # 空 -> skipped，立即标记防死循环
        te = time.time()
        ok = fused_fuzz.wait_all()
        exec_s += time.time() - te
        for api in pending:
            d = os.path.join(mut_root, f"{api.replace('.', '_')}__c0")
            # 执行收口完成才标记；僵死放弃的留待断点重做（LLM 会重新
            # 枚举覆盖 func_*.py，幂等）
            if ok.get(d, False) or not fused_fuzz.mutant_paths(d):
                done[api] = True
        with open(_func_done_path(), "w", encoding="utf-8") as f:
            json.dump(done, f)
        print(f"[func] 批次 {b // MUT_BATCH + 1}/"
              f"{(len(todo) + MUT_BATCH - 1) // MUT_BATCH} 完成 "
              f"({min(b + MUT_BATCH, len(todo))}/{len(todo)})", flush=True)
    if not todo:
        te = time.time()
        fused_fuzz.wait_all()
        exec_s += time.time() - te
    fused_fuzz.stop_progress_watchdog()

    n_func = 0
    for base, _, fns in os.walk(mut_root):
        n_func += sum(1 for fn in fns if fn.startswith("func_")
                      and fn.endswith(".py"))
    return {"apis": len(apis), "func_mutants": n_func,
            "llm_written": n_written, "skipped": n_skipped,
            "llm_gen_s": round(llm_s, 1), "exec_s": round(exec_s, 1),
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 4) bug 收集：retcode 非 -1/1/0（runerror + runcrash）
#    融合模式只记录 retcode，不落每案 stderr —— 对每个 bug 变体独立复跑
#    一次捕获 stderr 作为 bug 原因；不可复现时保留融合 retcode。
# ---------------------------------------------------------------------------
RC_PAT = re.compile(r"returned (-?\d+)")


def collect_bugs():
    import subprocess

    fuzz_res = os.path.join(OF_DIR, "fuzz_results")
    bug_dir = os.path.join(OF_DIR, "bugs")
    code_dir = os.path.join(bug_dir, "code")
    os.makedirs(code_dir, exist_ok=True)

    seen = {}
    for cat in ("runerror", "runcrash"):
        p = os.path.join(fuzz_res, f"{cat}.txt")
        if not os.path.exists(p):
            continue
        for line in set(open(p, encoding="utf-8").read().splitlines()):
            if not line.strip():
                continue
            path = line.split("{", 1)[0].strip()
            m = RC_PAT.search(line)
            seen[path] = (cat, int(m.group(1)) if m else None)

    def isolated_run(path):
        """独立复跑单个变体，捕获 (retcode, stderr)。

        stdout/stderr 落临时文件而非 PIPE：变体可能 fork 泄漏管道写端，
        communicate() 等 EOF 会被永久卡住；proc.wait() 只等直接子进程，
        不受描述符继承影响（与 fused_fuzz._one_run 同款防御）。独立会话 +
        超时组杀，保证不残留子进程。
        """
        out_f = err_f = None
        try:
            out_f = tempfile.TemporaryFile(mode="w+")
            err_f = tempfile.TemporaryFile(mode="w+")
            proc = subprocess.Popen(
                [config.FUZZ_PYTHON, path],
                stdout=out_f, stderr=err_f, text=True,
                start_new_session=True)
            try:
                proc.wait(timeout=config.FUZZ_TIMEOUT)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=30)
                except Exception:
                    pass
                rc = None
            try:
                err_f.seek(0)
                err = err_f.read()
            except Exception:
                err = ""
            return rc, err if rc is not None else \
                f"Timeout after {config.FUZZ_TIMEOUT}s\n{err}"
        except Exception as e:
            return None, f"<isolation spawn failed: {e}>"
        finally:
            for f in (out_f, err_f):
                try:
                    if f is not None:
                        f.close()
                except Exception:
                    pass

    def run_one(item):
        path, (cat, rc_fused) = item
        api = os.path.basename(os.path.dirname(path))
        rc_iso, stderr = None, ""
        try:
            rc_iso, stderr = isolated_run(path)
        except Exception as e:
            stderr = f"<isolation re-run failed: {e}>"
        code = ""
        if os.path.exists(path):
            code = open(path, encoding="utf-8", errors="replace").read()
        copy = os.path.join(code_dir, f"{api}__{os.path.basename(path)}")
        if code and not os.path.exists(copy):
            with open(copy, "w", encoding="utf-8") as f:
                f.write(code)
        return {"api": api, "mutant": path, "category": cat,
                "retcode_fused": rc_fused, "retcode_isolated": rc_iso,
                "stderr": stderr[-2000:], "code_file": copy}

    # 断点续收：已有 bugs.jsonl 里的变体不再重跑（收集需 1-2 小时，
    # 中途僵死重启后从断点继续，避免每次从头开始）
    done_path = os.path.join(bug_dir, "bugs.jsonl")
    done_recs = {}
    if os.path.exists(done_path):
        for line in open(done_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done_recs[r["mutant"]] = r
            except Exception:
                continue
    todo_items = [(p, c) for p, c in sorted(seen.items())
                  if p not in done_recs]

    # 只保留当前 seen 集合内的历史记录（排除旧冒烟测试的残留条目）
    bugs = [done_recs[p] for p, _ in sorted(seen.items()) if p in done_recs]
    n_done = 0
    jf = open(done_path, "a", encoding="utf-8")
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for rec in ex.map(run_one, todo_items):
                bugs.append(rec)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
                n_done += 1
                if n_done % 50 == 0:
                    print(f"[bugs] 已收集 {len(bugs)}/{len(seen)}", flush=True)
    finally:
        jf.close()
    for b in bugs[:5]:
        print(f"[bug] 例: {b['api']}/{os.path.basename(b['mutant'])} "
              f"{b['category']} fused_rc={b['retcode_fused']} "
              f"iso_rc={b['retcode_isolated']}", flush=True)
    print(f"[bugs] 完成 {len(bugs)}/{len(seen)}（本轮新收集 {n_done}）",
          flush=True)

    with open(done_path, "w", encoding="utf-8") as f:
        for b in bugs:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")

    # README：按 stderr 首个异常行聚类
    groups = {}
    for b in bugs:
        sig = "<no stderr>"
        for ln in b["stderr"].splitlines():
            if ln.strip() and not ln.startswith("  "):
                sig = ln.strip()[:160]
                break
        groups.setdefault(sig, []).append(b)
    with open(os.path.join(bug_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"# OneFlow bug 收集（retcode 非 -1/1/0）\n\n"
                f"- bug 变体总数: {len(bugs)}\n"
                f"- 涉及 API 数: {len({b['api'] for b in bugs})}\n"
                f"- 独立复跑可复现: "
                f"{sum(1 for b in bugs if b['retcode_isolated'] not in (0, -1, 1, None))}\n\n")
        for sig, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            f.write(f"## {sig}\n\n")
            f.write(f"- {len(items)} 个变体, 例: "
                    f"{', '.join(b['api'] + '/' + os.path.basename(b['mutant']) for b in items[:5])}\n\n")
    return {"total": len(bugs), "apis": len({b['api'] for b in bugs}),
            "reproduced": sum(1 for b in bugs
                              if b['retcode_isolated'] not in (0, -1, 1, None)),
            "dir": bug_dir}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _write_summary(summary):
    """写 run_summary.json / run_summary.md（bugs 未收集时省略该节）。"""
    md = ["# OneFlow 全量运行汇总", "",
          f"- API: {summary['apis_total']} 个"
          + (f"（前 {N} 个）" if N else "（全量）"),
          f"- 总耗时: {summary['total_seconds']}s",
          f"- help/extract/decompose: "
          f"{summary['stages']['help']}/{summary['stages']['extract']}/"
          f"{summary['stages']['decompose']} 条", ""]
    c = summary["stages"]["combos"]
    md.append(f"- 全组合+语法剪枝: {c['records']} 条记录, C_full 总和 "
              f"{c['full_sum']}, U 总和 {c['valid_sum']}")
    p = summary["stages"]["partition"]
    md.append(f"- 参数划分: {p['records']} 条记录, 共 {p['partitions']} 条划分")
    g = summary["stages"]["generate"]
    md.append(f"- 测试代码: {g['seed_files']} 个种子文件 (回退补齐 {g['fallback_filled']})")
    m = summary["mutation"]
    md.append(f"- 变异测试: {m['mutants']} 个变体, 执行 {m['results']}, "
              f"耗时 {m['seconds']}s (生成 {m['gen_s']}s + 执行 {m['exec_s']}s)")
    fm = summary.get("func_mutation")
    if fm:
        md.append(f"- 功能变异 (LLM 功能枚举维度): {fm['func_mutants']} 个"
                  f"功能变体 (LLM 物化 {fm['llm_written']}, skipped "
                  f"{fm['skipped']}), 耗时 {fm['seconds']}s "
                  f"(LLM 枚举 {fm['llm_gen_s']}s + 执行 {fm['exec_s']}s)")
    t = summary["time"]
    md.append(f"- 测试时间记账 (伴随监测时间单独计, 不计入): 代码生成 "
              f"{t['code_gen_s']}s + 变异生成 {t['mutate_gen_s']}s + "
              f"功能变异 {t['func_mutate_s']}s + 测试 loop {t['fuzz_exec_s']}s "
              f"= {t['test_total_s']}s")
    tk = summary.get("tokens") or {}
    md.append(f"- LLM token (全部后端 qwen3-next-80b-a3b-instruct): 总计 "
              f"{tk.get('total', 0)} (prompt {tk.get('prompt', 0)} / "
              f"completion {tk.get('completion', 0)}), 调用 "
              f"{tk.get('calls', 0)} 次 (失败 {tk.get('failed', 0)} 次)")
    for grp, agg in sorted((tk.get("by_group") or {}).items(),
                           key=lambda kv: -kv[1].get("total", 0)):
        md.append(f"  - {grp}: {agg.get('total', 0)} token, "
                  f"调用 {agg.get('calls', 0)} 次 (失败 "
                  f"{agg.get('failed', 0)} 次)")
    md.append(f"- 伴随监测自身耗时: {summary['companion_time_s']}s "
              f"(单独记账, 不算测试时间)")
    b = summary.get("bugs")
    if b:
        md.append(f"- bug 收集 (retcode 非 -1/1/0): {b['total']} 个, 涉及 "
                  f"{b['apis']} 个 API, 独立复跑可复现 {b['reproduced']} -> "
                  f"bugs/")
    with open(os.path.join(OF_DIR, "run_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OF_DIR, "run_summary.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main():
    t0 = time.time()
    summary = {"lib": LIB, "N": N, "stages": {}}

    # 伴随监测：默认启用（OF_DIR/companion），SF_COMPANION_DIR=0 显式关闭。
    # 观察者独立进程聚合 token/运行时/覆盖率，其耗时单独记账。
    comp_dir = os.environ.get("SF_COMPANION_DIR")
    if comp_dir == "0":
        comp_dir = None
    elif comp_dir is None:
        comp_dir = os.path.join(OF_DIR, "companion")
        os.environ["SF_COMPANION_DIR"] = comp_dir
    observer = companion.spawn_observer(comp_dir, interval=30)
    if observer:
        print(f"[companion] 伴随监测 -> {comp_dir} (pid {observer.pid})",
              flush=True)

    use_llm = False
    try:
        use_llm = bool(chat_endpoint("qwen_80b",
                                     [{"role": "user", "content": "ping"}],
                                     timeout=8).strip())
    except Exception:
        pass
    if not use_llm:
        print("[fatal] LLM 端点不可达，oneflow 无 unit 参考可回退，退出")
        sys.exit(2)
    summary["llm"] = True
    print(f"[oneflow] LLM 端点可用: True")

    names = build_seed()
    summary["apis_total"] = len(names)
    print(f"[seed] {len(names)} 个 API" + (f"（前 {N} 个）" if N else "（全量）"))

    p = step1_help.collect_help(LIB)
    helps = read_jsonl(p)
    summary["stages"]["help"] = len(helps)
    print(f"[help] {len(helps)} 条", flush=True)

    ts = time.time()
    p = step2_extract.extract_all(LIB)
    exts = read_jsonl(p)
    summary["stages"]["extract"] = len(exts)
    summary["stages"]["extract_s"] = round(time.time() - ts, 1)
    print(f"[extract] {len(exts)} 条", flush=True)

    ts = time.time()
    p = step3_decompose.decompose_all(LIB)
    decs = read_jsonl(p)
    summary["stages"]["decompose"] = len(decs)
    summary["stages"]["decompose_s"] = round(time.time() - ts, 1)
    print(f"[decompose] {len(decs)} 条", flush=True)

    p = run_mod.run_combos(LIB)
    combos = read_jsonl(p)
    summary["stages"]["combos"] = {
        "records": len(combos),
        "full_sum": sum(r["full_count"] for r in combos),
        "valid_sum": sum(r["valid_count"] for r in combos)}
    print(f"[combos] {len(combos)} 条记录, C_full 总和 "
          f"{summary['stages']['combos']['full_sum']}, U 总和 "
          f"{summary['stages']['combos']['valid_sum']}", flush=True)

    ts = time.time()
    p = partition.build_partitions(LIB, gen_init_code=True)
    parts = partition.load_partitions(LIB)
    summary["stages"]["partition"] = {
        "records": len(parts),
        "partitions": sum(len(r.get("param_partitions") or []) for r in parts),
        "seconds": round(time.time() - ts, 1)}
    print(f"[partition] {len(parts)} 条记录, 共 "
          f"{summary['stages']['partition']['partitions']} 条划分", flush=True)

    generate.RESULT_DIR = os.path.join(OF_DIR, "seeds")
    generate.STATUS_FILE = os.path.join(OF_DIR, "seeds", "fuzz_status.json")
    ts = time.time()
    seeds_dir = generate.generate_all(LIB)
    code_gen_s = time.time() - ts         # 代码生成桶（LLM 种子代码）
    n_missing = fill_missing_seeds(
        seeds_dir, {r["api_name"]: (r.get("init_code") or "")
                    for r in read_jsonl(config.OF_PARTITION)})
    n_fixed = validate_seeds(seeds_dir)
    n_files = sum(1 for b, _, fns in os.walk(seeds_dir)
                  for fn in fns if fn.endswith(".py"))
    summary["stages"]["generate"] = {"seed_files": n_files,
                                     "fallback_filled": n_missing,
                                     "syntax_fixed": n_fixed}
    print(f"[generate] {n_files} 个种子代码文件 "
          f"(回退补齐 {n_missing}, 语法修复 {n_fixed}) -> {seeds_dir}",
          flush=True)

    summary["mutation"] = run_mutation()
    print(f"[mutation] 变体 {summary['mutation']['mutants']} 个, "
          f"执行 {summary['mutation']['results']}, "
          f"耗时 {summary['mutation']['seconds']}s", flush=True)

    # 功能变异（变异阶段第二维度）：LLM 大胆枚举核心功能触发路径与
    # 多 API 调用组合；SF_FUNC_MUTATE=0 关闭
    if config.FUNC_MUTATION:
        summary["func_mutation"] = run_func_mutation()
        fm = summary["func_mutation"]
        print(f"[func] 功能变体 {fm['func_mutants']} 个 "
              f"(LLM 物化 {fm['llm_written']}, skipped {fm['skipped']}), "
              f"耗时 {fm['seconds']}s", flush=True)

    fused_fuzz.stop_progress_watchdog()   # 后续 bug 收集无 touch，停用看门狗

    # 测试时间记账：只含代码生成/变异/测试 loop，全部分开记数；
    # 伴随监测自身耗时单独记（companion_time_s），不计入测试时间。
    # 边界变异为纯 AST，无 LLM，token 记 0（func_mutate_s 是变异桶的 LLM 部分）。
    m, fm = summary["mutation"], summary.get("func_mutation") or {}
    summary["time"] = {
        "code_gen_s": round(code_gen_s, 1),
        "mutate_gen_s": m["gen_s"],
        "func_mutate_s": fm.get("llm_gen_s", 0.0),
        "fuzz_exec_s": round(m["exec_s"] + fm.get("exec_s", 0.0), 1),
        "test_total_s": round(code_gen_s + m["gen_s"]
                              + fm.get("llm_gen_s", 0.0)
                              + m["exec_s"] + fm.get("exec_s", 0.0), 1)}

    # 伴随监测终态聚合（停观察者 + --once 收尾），先落盘一次汇总：
    # bug 收集委托模式下驱动到此退出，汇总必须已写盘。
    final = companion.finalize_observer(observer, comp_dir)
    summary["tokens"] = (final or {}).get("tokens") or {}
    summary["companion_time_s"] = round(
        (final or {}).get("companion_cpu_s", 0.0), 1)
    summary["total_seconds"] = round(time.time() - t0, 1)
    _write_summary(summary)

    # bug 收集委托给独立短命进程（collect_bugs_oneflow.py）：驱动进程
    # 长跑数小时后线程状态退化，两次在收集起点确定性冻结；独立进程
    # 可任意杀/重启，配合 bugs.jsonl 断点续收。本驱动到此退出。
    if os.environ.get("SF_OF_COLLECT_INLINE") != "1":
        print("[bugs] 委托独立收集进程执行（collect_bugs_oneflow.py），"
              "驱动退出", flush=True)
        sys.exit(0)

    summary["bugs"] = collect_bugs()
    print(f"[bugs] {summary['bugs']['total']} 个 (涉及 "
          f"{summary['bugs']['apis']} 个 API, 独立复跑可复现 "
          f"{summary['bugs']['reproduced']}) -> {summary['bugs']['dir']}",
          flush=True)

    summary["total_seconds"] = round(time.time() - t0, 1)
    _write_summary(summary)
    print(f"\n[oneflow] 完成, 总耗时 {summary['total_seconds']}s, 汇总 -> "
          f"run_summary.json / run_summary.md")


if __name__ == "__main__":
    main()
