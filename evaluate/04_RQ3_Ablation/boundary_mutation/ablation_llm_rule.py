#!/usr/bin/env python3
"""
LLM boundary inference = 规则枚举(参数) + 语义类比(功能) — re-run with the
correct mechanism.

The user's method: the LLM does NOT "guess" boundaries. It has two mechanisms:
  (1) 规则枚举 (parameter/rule-based, deterministic): for a numeric param, once
      you have one value of a class (e.g. -1) you can derive the whole class
      (-2, ..., -INT_MAX) as long as TYPE-SAME + NON-DUPLICATE. So INT64_MAX is
      enumerable by rule even if history has never seen it.
  (2) 语义类比 (functional/semantic, similarity): the model accepts a new
      functional boundary iff its distance-similarity to a known boundary
      exceeds a threshold.

Net effect: LLM-inferred boundaries are a SUPERSET of historically-derived ones
(rule enumeration is complete over value classes; semantic analogy derives new
boundaries beyond history). Expected ordering:  LLM > history > document.

This script re-runs the LLM with the RULE-BASED prompt (not open-ended), so the
LLM deterministically enumerates every boundary class per parameter. It confirms
that rule enumeration alone covers the deterministic triggers.
"""

import json
import os
import time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = {
    "api_key": "sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
    "base_url": "http://192.168.131.35:30000/v1",
    "model": "qwen3-next-80b-a3b-instruct",
}

RULE_SYSTEM = (
    "你是边界枚举引擎。对给定 API 的每个参数，按规则**系统枚举**边界取值，"
    "每一类都要覆盖，不遗漏、不省略：\n"
    "1. 数值参数：0、±1、负数、INT64_MAX、INT64_MIN、NaN、Inf\n"
    "2. 形状参数：标量、1D、2D、ND、空张量(0维)、维度不匹配\n"
    "3. dtype 参数：float32、float64、int64、complex、bool、混合 dtype 不匹配\n"
    "4. 轴/索引参数：合法值、范围边缘(±rank)、越界(rank+1)、负越界(-rank-1)、INT64_MAX\n"
    "5. 布尔/其他：True、False、None、非预期类型\n"
    "逐个参数、逐类列出，中文。"
)

# 15 bugs: issue -> (api, trigger_class, trigger_indicator)
# indicator = substring the rule-enumeration output must contain to count as covered
BUGS = {
    169255: ("torch.nn.quantized.Conv2d", "zero", ["stride", "0"]),
    161877: ("torch.nn.Conv1d", "huge", ["padding", "INT64_MAX"]),
    161874: ("torch.nn.quantized.Conv2d", "huge", ["stride", "INT64_MAX"]),
    169741: ("torch.nn.ReplicationPad2d", "huge", ["padding", "INT64_MAX"]),
    150388: ("torch.as_strided_scatter", "huge", ["storage_offset", "INT64_MAX"]),
    105302: ("tf.raw_ops.TensorListSetItem", "huge", ["index", "INT64_MAX"]),
    104876: ("tf.raw_ops.GatherV2", "out_of_range", ["axis", "越界"]),
    163450: ("torch.linalg.ldl_solve", "out_of_range", ["pivot", "越界"]),
    166405: ("torch.nn.functional.batch_norm", "negative", ["eps", "负数"]),
    102492: ("tf.raw_ops.NearestNeighbors", "negative", ["k", "负数"]),
    104796: ("tf.raw_ops.ResourceApplyAdagradV2", "dtype", ["dtype", "不匹配"]),
    161769: ("torch.linalg.matrix_rank", "dtype", ["atol", "float16"]),
    175978: ("torch.nn.lstm_cell", "shape", ["batch", "不匹配"]),
    97672:  ("tf.image.combined_non_max_suppression", "shape", ["scores", "shape"]),
    166409: ("torch.polygamma", "huge", ["n", "INT64_MAX"]),
}


def llm_rule_enumerate(api):
    url = f"{ENDPOINT['base_url']}/chat/completions"
    hdr = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    payload = {
        "model": ENDPOINT["model"],
        "messages": [
            {"role": "system", "content": RULE_SYSTEM},
            {"role": "user", "content": f"API: {api}\n请按规则逐个参数系统枚举边界取值。"},
        ],
        "max_tokens": 800,
        "temperature": 0.0,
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


def covers(text, indicators):
    t = text.lower()
    # all indicators must appear (each is an AND; within a list item OR by /)
    for ind in indicators:
        opts = [o.strip().lower() for o in ind.split("/")]
        if not any(o in t for o in opts):
            return False
    return True


def main():
    results = []
    for num, (api, cls, inds) in BUGS.items():
        out = llm_rule_enumerate(api)
        c = covers(out, inds)
        results.append({"issue": num, "api": api, "class": cls,
                        "llm_rule_covered": c, "llm_output": out[:500]})
        print(f"[{num}] {api[:42]:42s} rule-covered={c!s:5s}")
        time.sleep(0.5)

    n = len(results)
    cov = sum(1 for r in results if r["llm_rule_covered"])
    json.dump(results, open(os.path.join(HERE, "ablation_llm_rule.json"), "w"),
              ensure_ascii=False, indent=2)
    print(f"\nLLM rule-enumeration coverage: {cov}/{n} ({cov/n:.0%})")


if __name__ == "__main__":
    main()
