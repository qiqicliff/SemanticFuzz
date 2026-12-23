"""
复现校验：在 unit 的 seed（extract/decompose/help/seed jsonl）下，用本目录的
全组合 + 语法剪枝实现重算每个 API 的组合数量，逐 API 对照 unit 的
{pt,tf}_combos.jsonl，并聚合对照 report.md 的全部统计数字。

    python verify_report.py            # 运行校验，全部一致退出码 0
    python run.py --verify             # 等价入口

校验三层：
  1. 逐 API：full_count / valid_count / prune_reasons / exact 与
     unit combos 记录完全一致（含命名空间与 unsupported 占位记录）；
  2. 聚合：analysis 统计量（n/min/median/mean/max/p90/p95/p99、直方图、
     剪枝原因、剪枝 API 数）与 report.md 各表逐格一致；
  3. 报告：用新结果渲染出的 report.md 与参考 report.md 逐行一致（可选，
     top-k 表以重算 combos 为输入时天然一致）。
"""

import json
import logging
import os
import re
import sys
import tempfile

import config
import step1_help
import step5_combos as combos_mod
import analyze as analyze_mod
import report as report_mod
from run import run_combos

log = logging.getLogger("sf.verify")


def _read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _dedup_last_wins(records):
    out = {}
    for d in records:
        out[d["api_name"]] = d
    return out


# ----------------------------------------------------------------------------
# 1) 逐 API 复现
# ----------------------------------------------------------------------------

def reproduce_combos(tmp_dir: str) -> dict:
    """在 unit seed 下用新实现重算两库组合，返回 {lib: {api: record}}。"""
    ref_dirs = {"output": config.UNIT_OUTPUT_DIR}
    result = {}
    for lib, prefix in (("pytorch", "pt"), ("tensorflow", "tf")):
        out_path = os.path.join(tmp_dir, f"{prefix}_combos.jsonl")
        run_combos(lib, out_path=out_path, ref_dirs=ref_dirs)
        result[lib] = _dedup_last_wins(_read_jsonl(out_path))
    return result


def _records_equal(a: dict, b: dict) -> bool:
    """比较两条组合记录的数量口径（full_count/valid_count/prune_reasons/exact）。"""
    for k in ("full_count", "valid_count", "valid_param_assignments", "exact"):
        if a.get(k) != b.get(k):
            return False
    if (a.get("prune_reasons") or {}) != (b.get("prune_reasons") or {}):
        return False
    if a.get("cardinalities") != b.get("cardinalities"):
        return False
    return True


# ----------------------------------------------------------------------------
# 2) report.md 表格解析
# ----------------------------------------------------------------------------

def _parse_report_tables(md_text: str) -> dict:
    """
    把 report.md 解析为 {section: {表头: {(row_label): value_str}}}。

    section: overall / pytorch / tensorflow；行标签取每表第一列。
    """
    sections = {}
    cur_section = None
    cur_table = None
    in_table = False
    for line in md_text.split("\n"):
        if line.startswith("## "):
            cur_section = line[3:].strip()
            sections.setdefault(cur_section, {})
            cur_table = None
            in_table = False
            continue
        if line.startswith("### "):
            cur_table = line[4:].strip()
            in_table = False
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                in_table = True  # 分隔行
                continue
            if not in_table:
                # 表头行
                cur_table = cur_table or "table"
                sections.setdefault(cur_section, {})[cur_table] = {"_header": cells}
                continue
            if cur_section is not None and cur_table is not None:
                tables = sections[cur_section].setdefault(cur_table, {})
                tables[cells[0]] = cells[1:]
    return sections


def _fmt_like_report(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return f"{v:,}"


def check_aggregates(analysis: dict, ref_sections: dict) -> list:
    """对照 report.md 的统计表，返回差异列表（空 = 全部一致）。"""
    diffs = []

    def expect(section, table, row, got_vals):
        want = ref_sections.get(section, {}).get(table, {}).get(row)
        if want is None:
            diffs.append(f"[missing] {section}/{table}/{row}")
            return
        want_vals = want if isinstance(want, list) else [want]
        got_str = [_fmt_like_report(v) for v in got_vals]
        if want_vals != got_str:
            diffs.append(f"[mismatch] {section}/{table}/{row}: "
                         f"report={want_vals} recomputed={got_str}")

    for section in ("overall", "pytorch", "tensorflow"):
        s = analysis[section]
        fc, vc, ratio = s["full_count"], s["valid_count"], s["validity_ratio"]
        t1 = "theoretical |C_full| (before type-binding)"
        t2 = "|U| (valid combination count after binding + pruning)"
        t3 = "validity ratio  |U| / |C_full|"
        # 直方图表头因实现细节可能带尾随空格差异，用模糊定位
        hist_tables = {k: v for k, v in ref_sections.get(section, {}).items()
                       if k.strip().startswith("|U| histogram")}
        hist_ref = list(hist_tables.values())[0] if hist_tables else {}

        expect(section, t1, "#APIs", [fc["n"]])
        for metric in ("min", "median", "mean", "max", "p90", "p95", "p99"):
            expect(section, t1, metric, [fc[metric]])
            expect(section, t2, metric, [vc[metric]])
            expect(section, t3, metric, [ratio[metric]])
        expect(section, t2, "#APIs", [vc["n"]])
        expect(section, t3, "#APIs", [ratio["n"]])

        for _, _, label in analyze_mod.HIST_BUCKETS:
            want = hist_ref.get(label)
            got = _fmt_like_report(s["valid_hist"].get(label, 0))
            if want is None or want != [got]:
                diffs.append(f"[mismatch] {section}/|U| histogram/{label}: "
                             f"report={want} recomputed=[{got}]")

        # 剪枝原因与 API 计数（正文 bullet）
        reasons_ref = {k: v for k, v in
                       ref_sections.get(section, {}).get("Prune reasons", {}).items()
                       if k != "_header"}
        got_reasons = {k: v for k, v in s["prune_reasons"].items()}
        for reason, vals in reasons_ref.items():
            got = _fmt_like_report(got_reasons.get(reason, 0))
            if vals != [got]:
                diffs.append(f"[mismatch] {section}/Prune reasons/{reason}: "
                             f"report={vals} recomputed=[{got}]")
        for reason in got_reasons:
            if reason not in reasons_ref and got_reasons[reason]:
                diffs.append(f"[extra] {section}/Prune reasons/{reason}: "
                             f"recomputed={got_reasons[reason]} 不在 report 中")

        n_apis = _fmt_like_report(s["n_apis"])
        n_pruned = _fmt_like_report(s["n_apis_pruned"])
        body = ref_sections.get(section, {}).get("_header")
        # bullet 行单独解析
        sec_body = SECTION_BODIES.get(section, "")
        if f"APIs with combination data: {n_apis}" not in sec_body:
            diffs.append(f"[mismatch] {section} APIs-with-combination-data: "
                         f"report 含 {n_apis}? body={sec_body[:80]!r}")
        if (f"APIs with any pruned combination (binding/type-incompat/dependency): "
                f"{n_pruned}") not in sec_body:
            diffs.append(f"[mismatch] {section} APIs-with-any-pruned: {n_pruned}")
    return diffs


SECTION_BODIES = {}


def _collect_section_bodies(md_text: str):
    bodies = {}
    cur = None
    buf = []
    for line in md_text.split("\n"):
        if line.startswith("## "):
            if cur:
                bodies[cur] = "\n".join(buf)
            cur = line[3:].strip()
            buf = []
        elif cur:
            buf.append(line)
    if cur:
        bodies[cur] = "\n".join(buf)
    return bodies


# ----------------------------------------------------------------------------
# 3) 主校验
# ----------------------------------------------------------------------------

def verify(verbose: bool = True) -> bool:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="sf_verify_") as tmp_dir:
        # --- 逐 API 复现 ---
        recomputed = reproduce_combos(tmp_dir)
        for lib, prefix in (("pytorch", "pt"), ("tensorflow", "tf")):
            ref = _dedup_last_wins(
                _read_jsonl(os.path.join(config.UNIT_OUTPUT_DIR,
                                         f"{prefix}_combos.jsonl")))
            got = recomputed[lib]
            only_ref = sorted(set(ref) - set(got))
            only_got = sorted(set(got) - set(ref))
            if only_ref or only_got:
                all_ok = False
                log.error("[%s] API 集合不一致: 仅ref=%d 仅新=%d 例: %s / %s",
                          lib, len(only_ref), len(only_got),
                          only_ref[:3], only_got[:3])
            n_bad = 0
            for api in sorted(set(ref) & set(got)):
                if not _records_equal(got[api], ref[api]):
                    n_bad += 1
                    if n_bad <= 5 and verbose:
                        log.error("[%s] %s 不一致:\n  ref=%s\n  new=%s",
                                  lib, api,
                                  {k: ref[api].get(k) for k in ("full_count", "valid_count", "prune_reasons")},
                                  {k: got[api].get(k) for k in ("full_count", "valid_count", "prune_reasons")})
            if n_bad:
                all_ok = False
                log.error("[%s] 逐 API 数量不一致: %d/%d", lib, n_bad, len(ref))
            else:
                log.info("[%s] 逐 API 复现一致: %d/%d 条记录", lib, len(ref), len(ref))

        # --- 聚合统计 vs report.md ---
        combos_paths = {
            "pytorch": os.path.join(tmp_dir, "pt_combos.jsonl"),
            "tensorflow": os.path.join(tmp_dir, "tf_combos.jsonl"),
        }
        analysis = analyze_mod.analyze(combos_paths)
        with open(config.UNIT_REPORT, encoding="utf-8") as f:
            ref_md = f.read()
        global SECTION_BODIES
        SECTION_BODIES = _collect_section_bodies(ref_md)
        ref_sections = _parse_report_tables(ref_md)
        diffs = check_aggregates(analysis, ref_sections)
        if diffs:
            all_ok = False
            for d in diffs[:30]:
                log.error("聚合不一致: %s", d)
            if len(diffs) > 30:
                log.error("... 共 %d 处聚合不一致", len(diffs))
        else:
            log.info("聚合统计与 report.md 完全一致（overall/pytorch/tensorflow）")

        # --- top-15 表逐行对照（top-k 表位于文档末尾，可能落在前一个 section 下） ---
        got_md = report_mod.render(
            out_path=os.path.join(tmp_dir, "report.md"),
            combos_paths=combos_paths)
        got_sections = _parse_report_tables(open(got_md, encoding="utf-8").read())

        def _find_topk(sections, lib):
            for sec in sections.values():
                for tkey, rows in sec.items():
                    if tkey.startswith(f"{lib} — top-"):
                        return rows
            return None

        for lib in ("pytorch", "tensorflow"):
            got_rows = _find_topk(got_sections, lib)
            ref_rows = _find_topk(ref_sections, lib)
            if got_rows is None or ref_rows is None:
                all_ok = False
                log.error("[%s] top-15 表缺失 (got=%s ref=%s)",
                          lib, got_rows is not None, ref_rows is not None)
                continue
            if got_rows != ref_rows:
                all_ok = False
                log.error("[%s] top-15 表不一致:\nref=%s\ngot=%s",
                          lib, ref_rows, got_rows)
            else:
                log.info("[%s] top-15 表逐行一致", lib)

    if verbose:
        print("\n" + ("=" * 60))
        print("复现校验: " + ("全部一致 ✅" if all_ok else "存在不一致 ❌"))
        print("=" * 60)
    return all_ok


if __name__ == "__main__":
    ok = verify()
    sys.exit(0 if ok else 1)
