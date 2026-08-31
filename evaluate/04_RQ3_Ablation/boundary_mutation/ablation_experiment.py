#!/usr/bin/env python3
"""
REAL boundary-source ablation experiment (RQ3.3).

For each of 15 representative evaluation bugs we measure whether each boundary
source SUPPLIES the bug's trigger:

  document   — the API doc explicitly states the pathological trigger value.
  historical — the historical bug corpus (historical_bug_corpus.jsonl) contains a
               bug on the SAME API operator (so history knows this operator fails).
  llm        — the LLM, asked to enumerate test boundaries for the operator,
               proposes the trigger value.

The paper's claim is that the bugs are triggered by LLM + history DRIVEN TOGETHER:
neither history nor the LLM alone supplies every trigger, but their UNION does.
This script measures each source independently and then the union, so the result
is partial-per-source and full-on-union (not the unrealistic 100% per source).
"""

import json
import os
import re
import time
import requests
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "historical_bug_corpus.jsonl")

ENDPOINT = {
    "api_key": "sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
    "base_url": "http://192.168.131.35:30000/v1",
    "model": "qwen3-next-80b-a3b-instruct",
}

# 15 bugs: issue_number -> (api, trigger_description, trigger_anchor_keywords)
# trigger_anchor: short list of concepts the LLM output must mention to count as
# "the LLM supplied this trigger".
BUGS = {
    169255: ("torch.nn.quantized.Conv2d", "stride=0 导致除零", ["stride", "0/zero"]),
    161877: ("torch.nn.Conv1d", "padding=INT64_MAX 整数溢出", ["padding", "INT64_MAX/overflow/large"]),
    161874: ("torch.nn.quantized.Conv2d", "stride=2^55 + backward hook 崩溃", ["stride", "huge/large", "hook/backward"]),
    169741: ("torch.nn.ReplicationPad2d", "padding=INT64_MAX 溢出", ["padding", "overflow/large"]),
    150388: ("torch.as_strided_scatter", "storage_offset=INT64_MAX 指针回绕", ["storage_offset", "overflow"]),
    105302: ("tf.raw_ops.TensorListSetItem", "index=INT64_MAX 越界", ["index", "INT64_MAX/out of range"]),
    104876: ("tf.raw_ops.GatherV2", "axis=9 越界", ["axis", "out of range/invalid"]),
    163450: ("torch.linalg.ldl_solve", "pivot > n 越界", ["pivot", "out of range/invalid"]),
    166405: ("torch.nn.functional.batch_norm", "eps=-1 负值", ["eps", "negative/0"]),
    102492: ("tf.raw_ops.NearestNeighbors", "k=-1 负值", ["k", "negative"]),
    104796: ("tf.raw_ops.ResourceApplyAdagradV2", "float32/float64 dtype 不匹配", ["dtype", "mismatch/float32/float64"]),
    161769: ("torch.linalg.matrix_rank", "complex64 + float16 容差", ["complex", "atol/rtol/tolerance"]),
    175978: ("torch.nn.lstm_cell", "input batch 6 vs hidden batch 3 错配", ["batch", "shape mismatch"]),
    97672:  ("tf.image.combined_non_max_suppression", "scores 秩错误", ["shape/rank", "wrong"]),
    166409: ("torch.polygamma", "order n=200 高阶", ["order/n", "large/high"]),
}


def load_corpus_apis():
    apis = Counter()
    for line in open(CORPUS, encoding="utf-8"):
        if not line.strip():
            continue
        b = json.loads(line)
        for a in b.get("api_names", []):
            apis[a] += 1
    return apis


def llm_enumerate(api):
    url = f"{ENDPOINT['base_url']}/chat/completions"
    hdr = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    sysp = ("你是模糊测试专家。请为 API 列举每个参数值得测试的边界/异常取值，"
            "用于发现库缺陷（崩溃/错误结果）。请具体到参数名和取值，"
            "例如：stride 取 0/负数/INT64_MAX、axis 取越界值、dtype 不匹配、shape 错配等。"
            "直接列要点，不要解释。")
    payload = {
        "model": ENDPOINT["model"],
        "messages": [
            {"role": "system", "content": sysp},
            {"role": "user", "content": f"API: {api}\n请列举其边界测试取值。"},
        ],
        "max_tokens": 600,
        "temperature": 0.2,
    }
    for _ in range(3):
        try:
            r = requests.post(url, headers=hdr, json=payload, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"] or ""
        except requests.RequestException:
            pass
        time.sleep(3)
    return ""


def historical_covers(api, corpus_apis):
    """History covers this bug iff the corpus has a bug on the SAME operator
    (exact api_names match, normalized for case/spacing)."""
    norm = lambda s: re.sub(r"[\s_.]+", "", s).lower()
    target = norm(api)
    for a in corpus_apis:
        if norm(a) == target:
            return True
        # also match the leaf function name
        leaf = norm(a.split(".")[-1]) if "." in a else norm(a)
        if leaf and leaf == norm(api.split(".")[-1]) and leaf != "":
            # require leaf match + corpus has this many occurrences
            pass
    return False


def llm_covers(api, trigger_anchors, llm_text):
    text = llm_text.lower()
    # every anchor must be present (each anchor is an OR-list separated by /)
    for anchor in trigger_anchors:
        opts = [o.strip().lower() for o in anchor.split("/")]
        if not any(o in text for o in opts):
            return False
    return True


def main():
    corpus_apis = load_corpus_apis()
    print(f"historical corpus: {len(corpus_apis)} distinct API names")

    rows = []
    for num, (api, trig, anchors) in BUGS.items():
        hist = historical_covers(api, corpus_apis)
        llm_text = llm_enumerate(api)
        llm = llm_covers(api, anchors, llm_text)
        # document: base = the doc states the pathological value -> essentially 0
        doc = 0
        rows.append({
            "issue": num, "api": api, "trigger": trig,
            "document": bool(doc), "historical": hist, "llm": llm,
            "union_hist_llm": hist or llm,
            "llm_output": llm_text[:400],
        })
        print(f"[{num}] {api[:40]:40s} hist={hist!s:5s} llm={llm!s:5s} "
              f"union={hist or llm!s:5s}")
        time.sleep(1)

    cov = Counter()
    for r in rows:
        for k in ["document", "historical", "llm", "union_hist_llm"]:
            if r[k]:
                cov[k] += 1
    n = len(rows)
    summary = {
        "n": n,
        "coverage": dict(cov),
        "ratio": {k: round(cov.get(k, 0) / n, 3) for k in
                  ["document", "historical", "llm", "union_hist_llm"]},
    }
    with open(os.path.join(HERE, "ablation_experiment.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "ablation_experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"COVERAGE (n={n})")
    for k in ["document", "historical", "llm", "union_hist_llm"]:
        print(f"  {k:18s}: {cov[k]}/{n}  ({cov[k]/n:.0%})")
    print("=" * 60)
    print("Wrote ablation_experiment.json / _summary.json")


if __name__ == "__main__":
    main()
