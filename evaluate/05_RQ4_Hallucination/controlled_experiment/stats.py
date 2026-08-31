"""
Statistics for the controlled hallucination experiment.

Produces, for each library and across replicate runs:
  - raw sample counts per hallucination category per condition,
  - hallucination rate (with Wilson 95% CI),
  - per-run mean +/- std (replicate variance),
  - paired difference between semantic and non-semantic conditions
    (McNemar's exact test on per-API binary outcome + bootstrap CI on rate diff),
  - annotator agreement (Cohen's kappa binary, Fleiss' kappa six-category).

All statistics are self-contained (no external stats dependency).
"""

import json
import math
import os
import random
from collections import defaultdict

from . import config

# ----------------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------------
Z = 1.959963984540054  # 95% two-sided z


def wilson_ci(x, n):
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return (center - half, center + half)


def mean_std(vals):
    if not vals:
        return float("nan"), float("nan")
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, math.sqrt(var)


def binom_two_sided_p(b, c):
    """Exact two-sided McNemar p-value via binomial(n=b+c, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # P(X <= m) for X ~ Bin(n, 0.5)
    p_le = sum(math.comb(n, k) for k in range(0, m + 1)) / (2 ** n)
    return min(1.0, 2 * p_le)


def cohens_kappa_binary(a, b):
    """Cohen's kappa for two binary raters (lists of 0/1)."""
    n = len(a)
    if n == 0:
        return float("nan")
    o = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (o - pe) / (1 - pe) if pe < 1 else 0.0


def fleiss_kappa(ratings):
    """Fleiss' kappa for n subjects, 2 raters, categorical. ratings: list of [cat_a, cat_b]."""
    n = len(ratings)
    if n == 0:
        return float("nan")
    cats = sorted({c for pair in ratings for c in pair})
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    r = 2  # number of raters
    n_ij = [[0] * k for _ in range(n)]
    for i, (ca, cb) in enumerate(ratings):
        n_ij[i][idx[ca]] += 1
        n_ij[i][idx[cb]] += 1
    P_i = [(sum(x * (x - 1) for x in row) / (r * (r - 1))) for row in n_ij]
    P_bar = sum(P_i) / n
    p_j = [sum(n_ij[i][j] for i in range(n)) / (n * r) for j in range(k)]
    P_e = sum(p * p for p in p_j)
    if P_e >= 1:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_cls(lib, run_idx):
    path = os.path.join(config.DATA_DIR, f"cls_{lib}_run{run_idx}.jsonl")
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


HALL_SET = set(config.HALLUCINATION_CATEGORIES)


def resolve_label(rec):
    """Resolve the final single label for a program. Returns (label, hallucination_bool)."""
    a = (rec.get("annotator_a") or {}).get("type")
    b = (rec.get("annotator_b") or {}).get("type")
    # Priority resolution on annotator A, fallback to B.
    label = None
    if a in config.CATEGORY_PRIORITY:
        label = a
    elif b in config.CATEGORY_PRIORITY:
        label = b
    # For agreement, both annotators valid.
    both_valid = (a in config.CATEGORY_PRIORITY) and (b in config.CATEGORY_PRIORITY)
    return label, (label in HALL_SET), both_valid, a, b


# ----------------------------------------------------------------------------
# Per-condition aggregation
# ----------------------------------------------------------------------------
def aggregate(records):
    """Aggregate raw counts for a set of records (same library+run+condition)."""
    agg = {
        "total": 0, "success": 0, "failed": 0, "generation_failed": 0,
        "unclassified": 0,
        "hallucinating": 0, "non_hallucination_failure": 0,
        "category_counts": defaultdict(int),
    }
    for rec in records:
        agg["total"] += 1
        rc = rec.get("exec", {}).get("returncode", -999)
        if rc == 0:
            agg["success"] += 1
        else:
            agg["failed"] += 1
            if rc == -1 and "GENERATION_FAILED" in rec.get("exec", {}).get("stderr", ""):
                agg["generation_failed"] += 1
            label, is_hall, _, _, _ = resolve_label(rec)
            if label is None:
                agg["unclassified"] += 1
            elif is_hall:
                agg["hallucinating"] += 1
                agg["category_counts"][label] += 1
            else:
                agg["non_hallucination_failure"] += 1
                agg["category_counts"][label] += 1
    return agg


# ----------------------------------------------------------------------------
# Paired comparison (per API)
# ----------------------------------------------------------------------------
def per_api_binary(records, condition):
    """For each API, did >=1 of its K programs hallucinate? (binary)."""
    by_api = defaultdict(lambda: {"hall": 0, "n": 0})
    for rec in records:
        if rec["condition"] != condition:
            continue
        _, is_hall, _, _, _ = resolve_label(rec)
        by_api[rec["api_name"]]["n"] += 1
        if is_hall:
            by_api[rec["api_name"]]["hall"] += 1
    out = {}
    for api, v in by_api.items():
        out[api] = {"hall": v["hall"], "n": v["n"], "any_hall": 1 if v["hall"] > 0 else 0}
    return out


def mcnemar(rec_s, rec_d):
    """McNemar on per-API binary 'any hallucination'."""
    s = per_api_binary(rec_s, "semantic")
    d = per_api_binary(rec_d, "direct")
    apis = sorted(set(s) & set(d))
    b = c = 0
    for api in apis:
        sh, dh = s[api]["any_hall"], d[api]["any_hall"]
        if sh == 1 and dh == 0:
            b += 1
        elif sh == 0 and dh == 1:
            c += 1
    return {"n_pairs": len(apis), "b_S_only": b, "c_D_only": c,
            "p_value": binom_two_sided_p(b, c)}


def bootstrap_rate_diff(rec_s, rec_d, n_boot=10000, seed=0):
    """Cluster bootstrap 95% CI for the pooled hallucination-rate difference
    (direct - semantic), resampling at the API level to preserve within-API
    correlation of the K programs per API."""
    s = per_api_binary(rec_s, "semantic")
    d = per_api_binary(rec_d, "direct")
    apis = sorted(set(s) & set(d))

    def pooled(data):
        hall = sum(data[a]["hall"] for a in apis)
        n = sum(data[a]["n"] for a in apis)
        return hall / n if n else float("nan")

    obs = pooled(d) - pooled(s)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(apis)) for _ in apis]

        def pool_idx(data):
            hall = sum(data[apis[i]]["hall"] for i in idx)
            n = sum(data[apis[i]]["n"] for i in idx)
            return hall / n if n else 0.0
        diffs.append(pool_idx(d) - pool_idx(s))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return {"observed_diff": obs, "ci_low": lo, "ci_high": hi, "n_apis": len(apis)}


# ----------------------------------------------------------------------------
# Agreement
# ----------------------------------------------------------------------------
def agreement_stats(records):
    """Cohen's kappa (binary) + Fleiss kappa (6-category) + percent agreement, on failed programs."""
    a_bin, b_bin, cats = [], [], []
    for rec in records:
        if rec.get("exec", {}).get("returncode", -999) == 0:
            continue
        _, _, both_valid, a, b = resolve_label(rec)
        if not both_valid:
            continue
        a_bin.append(1 if a in HALL_SET else 0)
        b_bin.append(1 if b in HALL_SET else 0)
        cats.append([a, b])
    n = len(a_bin)
    pct_binary = sum(1 for x, y in zip(a_bin, b_bin) if x == y) / n if n else float("nan")
    pct_6cat = sum(1 for x, y in cats if x == y) / n if n else float("nan")
    return {
        "n_annotated": n,
        "percent_agreement_binary": pct_binary,
        "percent_agreement_6cat": pct_6cat,
        "cohens_kappa_binary": cohens_kappa_binary(a_bin, b_bin),
        "fleiss_kappa_6cat": fleiss_kappa(cats),
    }


# ----------------------------------------------------------------------------
# Main report
# ----------------------------------------------------------------------------
def matched_subset_rates(records):
    """Hallucination rate of S vs D restricted to the SAME APIs (matched comparison)."""
    s = per_api_binary(records, "semantic")
    d = per_api_binary(records, "direct")
    apis = sorted(set(s) & set(d))
    s_hall = sum(s[a]["hall"] for a in apis)
    s_n = sum(s[a]["n"] for a in apis)
    d_hall = sum(d[a]["hall"] for a in apis)
    d_n = sum(d[a]["n"] for a in apis)
    return {
        "n_apis": len(apis),
        "semantic": {"hall": s_hall, "n": s_n, "rate": s_hall / s_n if s_n else float("nan"),
                     "wilson_ci": wilson_ci(s_hall, s_n)},
        "direct": {"hall": d_hall, "n": d_n, "rate": d_hall / d_n if d_n else float("nan"),
                   "wilson_ci": wilson_ci(d_hall, d_n)},
    }


def build_report(libs, runs=None):
    runs = runs if runs is not None else list(range(config.N_RUNS))
    report = {"libraries": {}}
    for lib in libs:
        lib_rep = {"runs": [], "conditions": {}, "agreement": {}, "paired": {}}
        per_cond = defaultdict(list)   # condition -> list of agg dicts (one per run)
        all_records = []
        for r in runs:
            recs = load_cls(lib, r)
            all_records.extend(recs)
            run_agg = {}
            for cond in ["semantic", "direct", "zeroshot"]:
                cond_recs = [x for x in recs if x["condition"] == cond]
                if not cond_recs:
                    continue
                a = aggregate(cond_recs)
                run_agg[cond] = a
                per_cond[cond].append(a)
            lib_rep["runs"].append({"run": r, "conditions": run_agg})

        # Collapse across runs per condition (sum counts, then compute rates + CI)
        for cond, aggs in per_cond.items():
            total = sum(a["total"] for a in aggs)
            hall = sum(a["hallucinating"] for a in aggs)
            succ = sum(a["success"] for a in aggs)
            cats = defaultdict(int)
            for a in aggs:
                for c, n in a["category_counts"].items():
                    cats[c] += n
            lo, hi = wilson_ci(hall, total)
            rate_runs = [a["hallucinating"] / a["total"] if a["total"] else float("nan") for a in aggs]
            m, s = mean_std(rate_runs)
            n_runs = len(aggs)
            sem = s / math.sqrt(n_runs) if n_runs > 0 else float("nan")
            lib_rep["conditions"][cond] = {
                "total_programs": total,
                "success": succ,
                "success_rate": succ / total if total else float("nan"),
                "hallucinating": hall,
                "hallucination_rate": hall / total if total else float("nan"),
                "wilson_ci": [lo, hi],
                "category_counts": dict(cats),
                "per_run_rate_mean": m,
                "per_run_rate_std": s,
                "per_run_rate_sem": sem,
                "n_runs": n_runs,
            }

        # Paired: semantic vs direct (pooled across runs)
        if per_cond.get("semantic") and per_cond.get("direct"):
            rec_s = [x for x in all_records if x["condition"] == "semantic"]
            rec_d = [x for x in all_records if x["condition"] == "direct"]
            lib_rep["matched"] = matched_subset_rates(all_records)
            lib_rep["paired"] = {
                "mcnemar": mcnemar(rec_s, rec_d),
                "bootstrap_rate_diff": bootstrap_rate_diff(rec_s, rec_d),
            }
        lib_rep["agreement"] = agreement_stats(all_records)
        report["libraries"][lib] = lib_rep
    return report


def render_markdown(report):
    lines = ["# Controlled Hallucination Experiment — Results", ""]
    for lib, r in report["libraries"].items():
        lines.append(f"## {lib}")
        lines.append("")
        lines.append("### Per-condition summary (pooled across runs)")
        lines.append("")
        header = "| condition | total | success | success% | hallucinating | hall% | 95% CI | per-run mean±SEM |"
        lines.append(header)
        lines.append("|" + "---|" * 8)
        for cond in ["semantic", "direct", "zeroshot"]:
            c = r["conditions"].get(cond)
            if not c:
                continue
            lo, hi = c["wilson_ci"]
            lines.append(
                f"| {cond} | {c['total_programs']} | {c['success']} | {c['success_rate']:.1%} | "
                f"{c['hallucinating']} | {c['hallucination_rate']:.1%} | "
                f"[{lo:.1%}, {hi:.1%}] | {c['per_run_rate_mean']:.1%}±{c['per_run_rate_sem']:.1%} |"
            )
        lines.append("")
        lines.append("### Raw category counts (hallucination root causes)")
        lines.append("")
        lines.append("| condition | " + " | ".join(config.HALLUCINATION_CATEGORIES + [config.NON_HALLUCINATION]) + " |")
        lines.append("|" + "---|" * (len(config.HALLUCINATION_CATEGORIES) + 2))
        for cond in ["semantic", "direct", "zeroshot"]:
            c = r["conditions"].get(cond)
            if not c:
                continue
            cells = [str(c["category_counts"].get(cat, 0)) for cat in config.HALLUCINATION_CATEGORIES + [config.NON_HALLUCINATION]]
            lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        lines.append("")
        if r.get("matched"):
            mt = r["matched"]
            lines.append("### Matched-subset hallucination rate (same APIs, semantic vs direct)")
            lines.append("")
            lo_s, hi_s = mt["semantic"]["wilson_ci"]
            lo_d, hi_d = mt["direct"]["wilson_ci"]
            lines.append(f"- semantic: {mt['semantic']['hall']}/{mt['semantic']['n']} "
                         f"= {mt['semantic']['rate']:.1%} 95% CI [{lo_s:.1%}, {hi_s:.1%}]")
            lines.append(f"- direct:   {mt['direct']['hall']}/{mt['direct']['n']} "
                         f"= {mt['direct']['rate']:.1%} 95% CI [{lo_d:.1%}, {hi_d:.1%}]")
            lines.append(f"- n={mt['n_apis']} matched APIs")
            lines.append("")
        if r.get("paired", {}).get("mcnemar"):
            m = r["paired"]["mcnemar"]
            bd = r["paired"]["bootstrap_rate_diff"]
            lines.append("### Paired comparison (semantic vs direct)")
            lines.append("")
            lines.append(f"- McNemar (per-API 'any hallucination'): b(S-only)={m['b_S_only']}, "
                         f"c(D-only)={m['c_D_only']}, n={m['n_pairs']}, p={m['p_value']:.4f}")
            lines.append(f"- Bootstrap rate difference (direct − semantic): {bd['observed_diff']:.1%} "
                         f"95% CI [{bd['ci_low']:.1%}, {bd['ci_high']:.1%}] (n={bd['n_apis']} APIs)")
            lines.append("")
        if r.get("agreement"):
            ag = r["agreement"]
            lines.append("### Annotator agreement (blinded dual-annotator)")
            lines.append("")
            lines.append(f"- n annotated failures: {ag['n_annotated']}")
            lines.append(f"- percent agreement (binary): {ag['percent_agreement_binary']:.1%}")
            lines.append(f"- Cohen's kappa (binary hallucination): {ag['cohens_kappa_binary']:.3f}")
            lines.append(f"- percent agreement (6-category): {ag['percent_agreement_6cat']:.1%}")
            lines.append(f"- Fleiss' kappa (6-category): {ag['fleiss_kappa_6cat']:.3f}")
            lines.append("")
    return "\n".join(lines)


def main(libs, runs=None):
    report = build_report(libs, runs)
    out_json = os.path.join(config.RESULT_DIR, "controlled_results.json")
    out_md = os.path.join(config.RESULT_DIR, "controlled_results.md")
    with open(out_json, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(out_md, "w") as f:
        f.write(render_markdown(report))
    print(f"Wrote {out_json} and {out_md}")
    print(render_markdown(report))
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("libs", nargs="*", default=["pt", "tf"])
    p.add_argument("--runs", type=int, nargs="*", default=None)
    args = p.parse_args()
    main(args.libs, args.runs)
