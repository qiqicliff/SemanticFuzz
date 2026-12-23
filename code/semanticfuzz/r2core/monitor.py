"""伴随监控（companion）：运行时间 / LLM token / coverage 的实时统计。

架构与 SF/src/companion.py 一致（收集不阻塞测试主进程）：

    生产者（driver / SF worker）                 观察者（独立进程）
    ├─ Monitor.event() ──events.jsonl──→        ├─ tail 事件流并聚合
    ├─ SF global_config.chat_endpoint           ├─ 合并 cov_parts/.coverage.*
    │   （写同一 events.jsonl）                  ├─ 读 progress.json
    └─ coverage 子进程 → cov_parts/.coverage.*   └─ 每 interval 写 stats_live.json

事件 schema（一行一个 JSON，与 SF/src/companion.py 完全兼容，SF 自己的
token 事件无需改动即可被 r2 观察者统计）：
    {"kind":"token","ts","endpoint","step","api","prompt","completion",
     "seconds","failed"}
    {"kind":"runtime","ts","api","stage","seconds"}
    {"kind":"api","ts","api","stage","status","seconds"}
    {"kind":"stage","ts","stage","status","seconds"}
    {"kind":"note","ts","msg",...}

观察者是纯 reader：永不改测试状态、永不杀进程（杀进程由 proc.EmergencyWatcher
和主驱动负责），因此监控本身不会造成实验失败。
"""

import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time

from .util import ensure_dir, load_json, meminfo, loadavg


# ---------------------------------------------------------------------------
# 生产者
# ---------------------------------------------------------------------------
class Monitor:
    """线程安全的事件生产者（每行 flush，O_APPEND 保证多进程追加不撕裂）。"""

    def __init__(self, leg_dir):
        self.dir = leg_dir
        self.path = os.path.join(leg_dir, "events.jsonl")
        self._lock = threading.Lock()
        self._fh = None
        ensure_dir(leg_dir)

    def event(self, kind, **fields):
        try:
            with self._lock:
                if self._fh is None:
                    self._fh = open(self.path, "a", encoding="utf-8", buffering=1)
                rec = {"kind": kind, "ts": round(time.time(), 3), **fields}
                self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass                          # 监控永不影响主流程

    # --- 语义化接口 ---------------------------------------------------
    def token(self, step="", api="", prompt=0, completion=0, seconds=0.0,
              endpoint="", failed=False, model=""):
        self.event("token", endpoint=endpoint, step=step, api=api,
                   prompt=int(prompt or 0), completion=int(completion or 0),
                   seconds=round(seconds, 3), failed=bool(failed), model=model)

    def runtime(self, stage, seconds, api=""):
        self.event("runtime", stage=stage, api=api,
                   seconds=round(seconds, 3))

    def api(self, api, stage, status="done", seconds=0.0, **extra):
        self.event("api", api=api, stage=stage, status=status,
                   seconds=round(seconds, 3), **extra)

    def stage(self, stage, status="done", seconds=0.0, **extra):
        self.event("stage", stage=stage, status=status,
                   seconds=round(seconds, 3), **extra)

    def note(self, msg, **extra):
        self.event("note", msg=msg, **extra)

    def close(self):
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None


# ---------------------------------------------------------------------------
# 事件聚合
# ---------------------------------------------------------------------------
def _tail_events(path, offset):
    tok = {"total": 0, "prompt": 0, "completion": 0, "calls": 0, "failed": 0,
           "seconds": 0.0, "by_step": {}, "by_group": {}}
    run = {"total_s": 0.0, "by_api": {}, "by_stage": {}, "count": 0}
    apis = {}
    n = 0
    if not os.path.exists(path):
        return offset, tok, run, apis, n
    with open(path, encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                break
            offset += len(line.encode("utf-8"))
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            kind = e.get("kind")
            if kind == "token":
                p = int(e.get("prompt") or 0)
                c = int(e.get("completion") or 0)
                s = float(e.get("seconds") or 0)
                bad = 1 if e.get("failed") else 0
                tok["prompt"] += p
                tok["completion"] += c
                tok["total"] += p + c
                tok["calls"] += 1
                tok["failed"] += bad
                tok["seconds"] += s
                step = e.get("step") or "unknown"
                agg = tok["by_step"].setdefault(
                    step, {"calls": 0, "failed": 0, "prompt": 0, "completion": 0})
                agg["calls"] += 1
                agg["failed"] += bad
                agg["prompt"] += p
                agg["completion"] += c
            elif kind == "runtime":
                s = float(e.get("seconds") or 0)
                run["total_s"] += s
                run["count"] += 1
                api = e.get("api") or ""
                stage = e.get("stage") or "unknown"
                run["by_stage"][stage] = run["by_stage"].get(stage, 0.0) + s
                if api:
                    run["by_api"][api] = run["by_api"].get(api, 0.0) + s
            elif kind == "api":
                api = e.get("api") or "?"
                stage = e.get("stage") or "?"
                st = e.get("status") or "done"
                rec = apis.setdefault(api, {})
                cell = rec.setdefault(stage, {"done": 0, "other": 0})
                if st == "done":
                    cell["done"] += 1
                else:
                    cell["other"] += 1
    for agg in tok["by_step"].values():
        agg["total"] = agg["prompt"] + agg["completion"]
    return offset, tok, run, apis, n


# ---------------------------------------------------------------------------
# coverage 合并
# ---------------------------------------------------------------------------
def merge_coverage(parts_dir, out_dir, source=None, do_report=True,
                   blocking=True):
    """把 cov_parts/.coverage.* 合并进 out_dir/.coverage。

    合并后原始分片被 coverage 自动删除（避免无限积攒）；do_report=True 时
    输出 coverage.json 并返回总量。

    并发安全：driver 的收尾合并与 monitor 观察进程会同时调用本函数，
    用 out_dir/.merge.lock 串行化（阻塞等待），避免两个进程同时写
    .coverage 造成 sqldb 损坏。
    """
    try:
        import coverage
    except ImportError:
        return None
    ensure_dir(out_dir)
    lock_path = os.path.join(out_dir, ".merge.lock")
    try:
        import fcntl
        lf = open(lock_path, "a+")
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(lf, flags)
    except Exception:
        if lf is not None:
            try:
                lf.close()
            except Exception:
                pass
        return None                     # 非阻塞模式下锁被占：本轮跳过合并
    try:
        return _merge_coverage_locked(parts_dir, out_dir, source, do_report)
    finally:
        if lf is not None:
            try:
                import fcntl
                fcntl.flock(lf, fcntl.LOCK_UN)
                lf.close()
            except Exception:
                pass


def _merge_coverage_locked(parts_dir, out_dir, source, do_report):
    import coverage
    combined = os.path.join(out_dir, ".coverage")
    files = sorted(glob.glob(os.path.join(parts_dir, ".coverage.*")))
    if files:
        try:
            cov = coverage.Coverage(data_file=combined)
            # 关键：combine 只把新分片并入"内存中的当前数据"，
            # 必须 load() 既有 .coverage 才能跨轮次累加（等价 coverage
            # combine --append）。否则每轮合并都会覆盖掉之前的结果。
            if os.path.exists(combined):
                try:
                    cov.load()
                except Exception:
                    pass
            cov.combine(data_paths=files, strict=False)
            cov.save()
        except Exception as e:
            print(f"[monitor] coverage combine 失败: {e}", flush=True)
            return None
        for f in files:
            try:
                os.remove(f)
            except OSError:
                pass
    if not os.path.exists(combined):
        return None
    if not do_report:
        # 优先复用最近一次全量 json_report 的精确口径（covered_lines 只统计
        # 可执行语句行）。没有报告时退回廉价统计（load+lines），并标记
        # quick=True，避免覆盖 driver 的精确结果。
        p = os.path.join(out_dir, "coverage.json")
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    rep = json.load(f)
                totals = rep.get("totals") or {}
                return {
                    "covered_lines": totals.get("covered_lines", 0),
                    "num_statements": totals.get("num_statements", 0),
                    "percent": round(float(totals.get("percent_covered", 0.0)), 2),
                    "files": len(rep.get("files") or {}),
                }
            except Exception:
                pass
        covered, nfiles = _quick_covered(combined, source)
        return {"covered_lines": covered, "num_statements": None,
                "percent": None, "files": nfiles, "quick": True}
    try:
        cov2 = coverage.Coverage(
            data_file=combined,
            source=[source] if source else None)
        cov2.load()
        tmp = os.path.join(out_dir, "coverage.json.tmp")
        cov2.json_report(outfile=tmp)
        with open(tmp, encoding="utf-8") as f:
            rep = json.load(f)
        os.replace(tmp, os.path.join(out_dir, "coverage.json"))
        totals = rep.get("totals") or {}
        try:
            with open(os.path.join(out_dir, "num_statements.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"source": source,
                           "num_statements": totals.get("num_statements", 0),
                           "covered_lines": totals.get("covered_lines", 0)},
                          f)
        except Exception:
            pass
        return {
            "covered_lines": totals.get("covered_lines", 0),
            "num_statements": totals.get("num_statements", 0),
            "percent": round(float(totals.get("percent_covered", 0.0)), 2),
            "files": len(rep.get("files") or {}),
        }
    except Exception as e:
        print(f"[monitor] coverage 报告失败: {e}", flush=True)
        return None


def _read_progress(leg_dir):
    prog = load_json(os.path.join(leg_dir, "progress.json"))
    if prog:
        return prog
    state = load_json(os.path.join(leg_dir, "state.json"))
    if not state:
        return {}
    counts = {}
    for recs in (state.get("apis") or {}).values():
        for stage, rec in recs.items():
            c = counts.setdefault(stage, {"done": 0, "failed": 0})
            if rec.get("status") == "done":
                c["done"] += 1
            elif rec.get("status") in ("failed", "error"):
                c["failed"] += 1
    return {"apis_tracked": len(state.get("apis") or {}),
            "stages": counts,
            "globals": {k: v.get("status") for k, v in
                        (state.get("globals") or {}).items()},
            "counters": state.get("counters") or {},
            "updated": state.get("updated")}


def _quick_covered(combined, source):
    """从合并库快速统计 covered lines / 文件数（不做静态语句分析）。"""
    import coverage
    try:
        cov = coverage.Coverage(data_file=combined)
        cov.load()
        data = cov.get_data()
        files = data.measured_files()
        if source:
            prefix = source.rstrip("/") + "/"
            files = [f for f in files if f.startswith(prefix)]
        covered = 0
        for f in files:
            try:
                covered += len(data.lines(f) or ())
            except Exception:
                pass
        return covered, len(files)
    except Exception:
        return 0, 0


# ---------------------------------------------------------------------------
# 跨轮次累计（_tail_events 每次只返回新增行；stats_live 需要累计值）
# ---------------------------------------------------------------------------
def _new_tok():
    return {"total": 0, "prompt": 0, "completion": 0, "calls": 0,
            "failed": 0, "seconds": 0.0, "by_step": {}, "by_group": {}}


def _accum_tok(acc, new):
    for k in ("total", "prompt", "completion", "calls", "failed"):
        acc[k] += new.get(k, 0)
    acc["seconds"] += new.get("seconds", 0.0)
    for grp in ("by_step", "by_group"):
        for name, v in (new.get(grp) or {}).items():
            dst = acc[grp].setdefault(
                name, {"calls": 0, "failed": 0, "prompt": 0,
                       "completion": 0, "total": 0})
            for k in ("calls", "failed", "prompt", "completion", "total"):
                dst[k] += v.get(k, 0)


def _accum_run(acc, new):
    acc["total_s"] += new.get("total_s", 0.0)
    acc["count"] += new.get("count", 0)
    for k, v in (new.get("by_stage") or {}).items():
        acc["by_stage"][k] = acc["by_stage"].get(k, 0.0) + v
    for k, v in (new.get("by_api") or {}).items():
        acc["by_api"][k] = acc["by_api"].get(k, 0.0) + v


def _method_usage(leg_dir, cache):
    """DFuzz/MirrorFuzz 自己写的 llm_usage.jsonl（增量读取）。

    这些基线不走 r2 的 events 通道；为让 tqdm postfix 与 live stats 也能
    看到 token，观察者增量扫描腿目录下的 llm_usage.jsonl（append-only）。
    """
    total = {"calls": 0, "prompt": 0, "completion": 0, "total": 0}
    # 只查已知位置，避免在 SF/FreeFuzz 的几十万程序目录上做递归 glob
    cands = [
        os.path.join(leg_dir, "llm_usage.jsonl"),
        os.path.join(leg_dir, "tool", "gen_program", "llm_usage.jsonl"),
        os.path.join(leg_dir, "run", "tree", "llm_usage.jsonl"),
    ]
    cands += glob.glob(os.path.join(leg_dir, "run", "shards", "*",
                                    "gen_program", "llm_usage.jsonl"))
    for p in cands:
        if not os.path.exists(p):
            continue
        # [offset, 未完成尾行, calls, prompt, completion]（累计值）
        st = cache.setdefault(p, [0, b"", 0, 0, 0])
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        if size < st[0]:                # 文件被重写
            st[0], st[1], st[2], st[3], st[4] = 0, b"", 0, 0, 0
        if size > st[0]:
            try:
                with open(p, "rb") as f:
                    f.seek(st[0])
                    data = st[1] + f.read()
                st[0] = size
            except OSError:
                data = b""
            parts = data.split(b"\n")
            st[1] = parts.pop()         # 未写完的尾行
            for raw in parts:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                st[2] += 1
                st[3] += int(rec.get("prompt") or 0)
                st[4] += int(rec.get("completion") or 0)
        total["calls"] += st[2]
        total["prompt"] += st[3]
        total["completion"] += st[4]
    total["total"] = total["prompt"] + total["completion"]
    return total


def _accum_apis(acc, new):
    for api, stages in (new or {}).items():
        rec = acc.setdefault(api, {})
        for stage, cell in stages.items():
            dst = rec.setdefault(stage, {"done": 0, "other": 0})
            dst["done"] += cell.get("done", 0)
            dst["other"] += cell.get("other", 0)


# ---------------------------------------------------------------------------
# coverage 时间序列表：time / tested samples / coverage
# ---------------------------------------------------------------------------
def _count_lines_incremental(path, cache, needle=None):
    """增量统计文件行数（可只统计含 needle 的行）。cache: {path: [off, n]}。"""
    st = cache.setdefault(path, [0, 0])
    try:
        size = os.path.getsize(path)
    except OSError:
        return st[1]
    if size < st[0]:                    # 文件被重写（如 output.jsonl 排序）
        st[0], st[1] = 0, 0
    if size == st[0]:
        return st[1]
    try:
        with open(path, "rb") as f:
            f.seek(st[0])
            data = f.read()
        st[0] = size
        if needle is None:
            st[1] += data.count(b"\n")
        else:
            st[1] += data.count(needle)
    except OSError:
        pass
    return st[1]


def _tested_samples(leg_dir, cache):
    """已测试样本数：覆盖率 journal done 优先；SF 用 fuzz_results 分类行数。"""
    j = os.path.join(leg_dir, "coverage", "journal.jsonl")
    n = _count_lines_incremental(j, cache, b'"ev": "done"')
    if n:
        return n
    fz = os.path.join(leg_dir, "fuzz_results")
    total = 0
    for cat in ("success", "exception", "runerror", "runcrash", "timeout"):
        p = os.path.join(fz, f"{cat}.txt")
        if os.path.exists(p):
            total += _count_lines_incremental(p, cache)
    if total:
        return total
    prog = _read_progress(leg_dir)
    try:
        return int(prog.get("samples_done") or prog.get("programs_executed") or 0)
    except Exception:
        return 0


def _append_series(leg_dir, started_ts, stats, prog, cov, samples, final=False):
    row = {
        "timestamp": time.strftime("%F %T"),
        "elapsed_s": round(time.time() - started_ts, 1),
        "phase": prog.get("phase") or "",
        "apis_done": prog.get("apis_done"),
        "apis_planned": prog.get("apis_planned"),
        "tested_samples": int(samples or 0),
        "covered_lines": (cov or {}).get("covered_lines", 0),
        "num_statements": (cov or {}).get("num_statements"),
        "coverage_pct": (cov or {}).get("percent"),
        "coverage_source": ("quick" if (cov or {}).get("quick")
                            else ("exact" if cov else "none")),
        "tokens_total": (stats.get("tokens") or {}).get("total", 0),
        "final": bool(final),
    }
    try:
        with open(os.path.join(leg_dir, "coverage_series.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return row


def _plot_leg_curve(leg_dir, rows):
    """coverage/time 与 samples/time 两张 SVG 折线图（零依赖）。"""
    pts = [(float(r.get("elapsed_s") or 0), float(r.get("coverage_pct") or 0))
           for r in rows if r.get("coverage_pct") is not None]
    if not pts:
        return "", ""
    from .svgplot import line_chart
    label = (os.path.basename(os.path.dirname(leg_dir)) + "/"
             + os.path.basename(leg_dir))
    p1 = line_chart(os.path.join(leg_dir, "coverage_curve.svg"),
                    [(label, pts)], title="coverage vs. time",
                    xlabel="elapsed (s)", ylabel="coverage (%)")
    pts2 = [(float(r.get("elapsed_s") or 0),
             int(r.get("tested_samples") or 0)) for r in rows]
    p2 = line_chart(os.path.join(leg_dir, "samples_curve.svg"),
                    [(label, pts2)], title="tested samples vs. time",
                    xlabel="elapsed (s)", ylabel="tested samples")
    return p1, p2


def write_series_table(leg_dir, max_rows=120, md_rows=40):
    """把 coverage_series.jsonl 落成 CSV / Markdown 表格，并返回摘要。"""
    path = os.path.join(leg_dir, "coverage_series.jsonl")
    rows = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    # 去重（同一 elapsed_s+样本数+覆盖率只保留最后一条）
    dedup = {}
    for r in rows:
        key = (r.get("elapsed_s"), r.get("tested_samples"),
               r.get("covered_lines"))
        dedup[key] = r
    rows = sorted(dedup.values(), key=lambda r: (r.get("elapsed_s") or 0))
    cols = ["timestamp", "elapsed_s", "tested_samples", "apis_done", "phase",
            "covered_lines", "num_statements", "coverage_pct",
            "coverage_source", "tokens_total", "final"]
    csv_path = os.path.join(leg_dir, "coverage_series.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})
    # 下采样
    def _pick(limit):
        if len(rows) <= limit:
            return rows
        step = (len(rows) - 1) / max(1, limit - 1)
        idx = sorted({min(len(rows) - 1, round(i * step))
                      for i in range(limit)})
        return [rows[i] for i in idx]

    md_path = os.path.join(leg_dir, "coverage_series.md")
    if rows:
        head = ["时间", "已测样本", "已测API", "阶段", "覆盖行", "总行",
                "覆盖率", "token", "final"]
        lines = ["# coverage 时间序列表", "",
                 f"数据点: {len(rows)}（下表为下采样 ≤{md_rows} 行；完整数据见 "
                 f"`coverage_series.csv`）", "",
                 "| " + " | ".join(head) + " |",
                 "|" + "---|" * len(head)]
        for r in _pick(md_rows):
            lines.append("| " + " | ".join(str(x) for x in [
                r.get("timestamp"), r.get("tested_samples"),
                r.get("apis_done"), r.get("phase"),
                r.get("covered_lines"), r.get("num_statements"),
                (str(r.get("coverage_pct")) + "%") if r.get("coverage_pct")
                is not None else "-",
                r.get("tokens_total"),
                "Y" if r.get("final") else "",
            ]) + " |")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    plot, plot_samples = _plot_leg_curve(leg_dir, rows) if rows else ("", "")
    return {
        "points": len(rows),
        "csv": csv_path if rows else "",
        "md": md_path if rows else "",
        "plot": plot,
        "plot_samples": plot_samples,
        "first": rows[0] if rows else None,
        "last": rows[-1] if rows else None,
        "rows": _pick(max_rows),
    }


# ---------------------------------------------------------------------------
# 观察者主循环
# ---------------------------------------------------------------------------
def observe(leg_dir, interval=20, once=False, cov_parts=None, cov_out=None,
            source=None, report_every=600, history_every=60, merge_every=30,
            do_report=True, series_every=30, started_ts=None):
    events_path = os.path.join(leg_dir, "events.jsonl")
    cov_parts = cov_parts or os.path.join(leg_dir, "cov_parts")
    cov_out = cov_out or os.path.join(leg_dir, "coverage")
    ensure_dir(leg_dir)
    offset = 0
    n_events = 0
    cpu_total = 0.0
    ppid0 = os.getppid()
    cov_sig = None
    cov_cached = None
    # 首次全量报告延后一个 report_every：torch/TF 的 json_report 要数十秒，
    # 且会与 driver 收尾的全量报告争抢 .merge.lock（短跑会因此多花 1-2 分钟）。
    # 实时面板用廉价 covered-lines 统计即可，精确报告交给 driver 收尾。
    rep_at = time.time()
    merge_at = 0.0
    hist_at = 0.0
    series_at = 0.0
    series_cache = {}
    tok_acc = _new_tok()
    run_acc = {"total_s": 0.0, "by_api": {}, "by_stage": {}, "count": 0}
    apis_acc = {}
    usage_cache = {}
    if started_ts is None:
        try:
            m = json.load(open(os.path.join(leg_dir, "manifest.json"),
                               encoding="utf-8"))
            started_ts = float(m.get("started_ts") or 0) or None
        except Exception:
            started_ts = None
    if not started_ts:
        started_ts = time.time()
    last = {}

    while True:
        t0 = time.time()
        offset, tok, run, apis, n = _tail_events(events_path, offset)
        n_events += n
        _accum_tok(tok_acc, tok)
        _accum_run(run_acc, run)
        _accum_apis(apis_acc, apis)

        # coverage 合并：有新分片且距上次合并超过 merge_every 才做
        try:
            n_parts = len(glob.glob(os.path.join(cov_parts, ".coverage.*")))
        except OSError:
            n_parts = 0
        now = time.time()
        if now - merge_at >= merge_every or once:
            due_report = (do_report and once) or (not once and
                                                  now - rep_at >= report_every)
            cov = merge_coverage(cov_parts, cov_out, source=source,
                                 do_report=due_report, blocking=once)
            if cov:
                cov_cached = cov
                if due_report and not cov.get("quick"):
                    rep_at = now
            merge_at = now

        progress = _read_progress(leg_dir)
        info = meminfo()
        m_usage = _method_usage(leg_dir, usage_cache)
        tok_view = dict(tok_acc)
        if m_usage["total"]:
            tok_view["prompt"] = tok_acc.get("prompt", 0) + m_usage["prompt"]
            tok_view["completion"] = (tok_acc.get("completion", 0)
                                      + m_usage["completion"])
            tok_view["total"] = tok_acc.get("total", 0) + m_usage["total"]
            tok_view["calls"] = tok_acc.get("calls", 0) + m_usage["calls"]
            tok_view["method_usage"] = m_usage
        stats = {
            "dir": leg_dir,
            "tokens": tok_view,
            "runtime": {
                "total_s": round(run_acc["total_s"], 1),
                "count": run_acc["count"],
                "by_stage": {k: round(v, 1) for k, v in
                             sorted(run_acc["by_stage"].items())},
                "by_api_top20": dict(sorted(run_acc["by_api"].items(),
                                            key=lambda kv: -kv[1])[:20]),
            },
            "apis": {k: v for k, v in list(apis_acc.items())[:500]},
            "progress": progress,
            "coverage": cov_cached,
            "coverage_parts_pending": n_parts,
            "events": n_events,
            "mem": info,
            "load": loadavg(),
            "companion_cpu_s": round(cpu_total + time.time() - t0, 3),
            "pid": os.getpid(),
            "updated_at": time.strftime("%F %T"),
        }
        stats["tested_samples"] = _tested_samples(leg_dir, series_cache)
        tmp = os.path.join(leg_dir, "stats_live.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(leg_dir, "stats_live.json"))

        if once or now - series_at >= series_every:
            _append_series(leg_dir, started_ts, stats, progress, cov_cached,
                           stats["tested_samples"], final=once)
            series_at = now
            if once:
                write_series_table(leg_dir)

        if now - hist_at >= history_every or once:
            hist = {
                "t": stats["updated_at"],
                "tokens_total": tok_view["total"],
                "calls": tok_view["calls"],
                "runtime_s": stats["runtime"]["total_s"],
                "coverage_pct": (cov_cached or {}).get("percent"),
                "covered_lines": (cov_cached or {}).get("covered_lines"),
                "mem_avail_mb": info["available_mb"],
                "progress": progress.get("stages") or {},
                "globals": progress.get("globals") or {},
            }
            try:
                with open(os.path.join(leg_dir, "stats_history.jsonl"), "a",
                          encoding="utf-8") as f:
                    f.write(json.dumps(hist, ensure_ascii=False) + "\n")
            except OSError:
                pass
            hist_at = now

        last = {"tokens": tok_view.get("total", 0),
                "coverage": cov_cached, "events": n_events}
        cpu_total += time.time() - t0

        if once:
            break
        if os.getppid() != ppid0:
            break                     # 驱动已退出，别做孤儿常驻
        time.sleep(interval)
    return last


# ---------------------------------------------------------------------------
# 进程管理
# ---------------------------------------------------------------------------
def spawn_observer(leg_dir, interval=20, cov_parts=None, cov_out=None,
                   source=None, log_path=None):
    """拉起伴随观察者（daemon 语义：父进程退出后一个周期内自退）。"""
    cmd = [sys.executable, "-m", "r2core.monitor",
           "--dir", leg_dir, "--interval", str(interval)]
    if cov_parts:
        cmd += ["--cov-parts", cov_parts]
    if cov_out:
        cmd += ["--cov-out", cov_out]
    if source:
        cmd += ["--source", source]
    if log_path:
        ensure_dir(os.path.dirname(log_path) or ".")
        fh = open(log_path, "a", encoding="utf-8", buffering=1)
    else:
        fh = subprocess.DEVNULL
    env = dict(os.environ)
    r2_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = r2_root + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, env=env,
                            start_new_session=True)


def finalize_observer(proc, leg_dir, cov_parts=None, cov_out=None, source=None,
                      timeout=3600, do_report=True):
    """停观察者 -> 独立进程做一次完整终态聚合 -> 返回终态 stats。"""
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    cmd = [sys.executable, "-m", "r2core.monitor", "--dir", leg_dir, "--once"]
    if cov_parts:
        cmd += ["--cov-parts", cov_parts]
    if cov_out:
        cmd += ["--cov-out", cov_out]
    if source:
        cmd += ["--source", source]
    if not do_report:
        cmd += ["--no-report"]
    env = dict(os.environ)
    r2_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = r2_root + os.pathsep + env.get("PYTHONPATH", "")
    try:
        subprocess.run(cmd, timeout=timeout, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, env=env)
    except Exception:
        pass
    try:
        write_series_table(leg_dir)
    except Exception:
        pass
    return load_json(os.path.join(leg_dir, "stats_live.json"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main():
    import argparse
    ap = argparse.ArgumentParser(description="r2 伴随监控进程")
    ap.add_argument("--dir", required=True, help="实验腿目录")
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--cov-parts", default=None)
    ap.add_argument("--cov-out", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--report-every", type=int, default=600)
    ap.add_argument("--history-every", type=int, default=60)
    ap.add_argument("--merge-every", type=int, default=30)
    ap.add_argument("--series-every", type=int, default=30)
    ap.add_argument("--no-report", action="store_true",
                    help="终态只合并不做全量 coverage 报告（driver 已报告时用）")
    args = ap.parse_args()
    observe(args.dir, interval=args.interval, once=args.once,
            cov_parts=args.cov_parts, cov_out=args.cov_out,
            source=args.source, report_every=args.report_every,
            history_every=args.history_every, merge_every=args.merge_every,
            do_report=not args.no_report, series_every=args.series_every)


if __name__ == "__main__":
    _main()
