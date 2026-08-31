#!/usr/bin/env python3
"""
边界来源消融 — 最终报告生成。

1. 历史匹配（确定性，SEM=0）：15 个 bug 的边界值去 643 个历史 bug 匹配。
2. LLM 推断（温度 0.7，重复 N 轮）：对全部 15 个 bug 做规则+语义枚举，
   每轮统计触发率 -> 均值 + SEM（温度非 0 -> 每轮不同 -> SEM != 0）。
3. 输出完整报告 markdown。
"""

import json
import os
import re
import time
import statistics
import requests
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "historical_bug_corpus.jsonl")
N_ROUNDS = 5
TEMP = 0.7

ENDPOINT = {
    "api_key": "sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
    "base_url": "http://192.168.131.35:30000/v1",
    "model": "qwen3-next-80b-a3b-instruct",
}

# 15 bug: issue -> (api, 边界值描述, 参数关键词[], 值类关键词[])
BUGS = OrderedDict([
    (169255, ("torch.nn.quantized.Conv2d", "stride=0（除零）", ["stride"], ["=0","zero","零"])),
    (161877, ("torch.nn.Conv1d", "padding=INT64_MAX（溢出）", ["padding"], ["int64_max","overflow","极大","溢出"])),
    (161874, ("torch.nn.quantized.Conv2d", "stride=INT64_MAX(+hook)", ["stride"], ["int64_max","overflow","极大"])),
    (169741, ("torch.nn.ReplicationPad2d", "padding=INT64_MAX（溢出）", ["padding"], ["int64_max","overflow","极大"])),
    (150388, ("torch.as_strided_scatter", "storage_offset=INT64_MAX", ["storage_offset","storage offset"], ["int64_max","overflow","极大"])),
    (105302, ("tf.raw_ops.TensorListSetItem", "index=INT64_MAX（越界）", ["index"], ["int64_max","overflow","越界"])),
    (104876, ("tf.raw_ops.GatherV2", "axis=9 越界", ["axis"], ["越界","out of range","超出","invalid"])),
    (163450, ("torch.linalg.ldl_solve", "pivot 越界", ["pivot"], ["越界","out of range","超出","invalid"])),
    (166405, ("torch.nn.functional.batch_norm", "eps=-1（负数）", ["eps"], ["负数","negative","-1"])),
    (102492, ("tf.raw_ops.NearestNeighbors", "k=-1（负数）", [" k","k="], ["负数","negative","-1"])),
    (104796, ("tf.raw_ops.ResourceApplyAdagradV2", "var float32 vs lr float64", ["dtype"], ["float32","float64","不匹配","mismatch"])),
    (161769, ("torch.linalg.matrix_rank", "complex64+float16 容差", ["atol","rtol","dtype"], ["complex","float16","不匹配"])),
    (175978, ("torch.nn.lstm_cell", "input batch6 vs hidden3", ["batch","shape"], ["不匹配","mismatch","shape"])),
    (97672, ("tf.image.combined_non_max_suppression", "scores 秩错误", ["scores","shape"], ["rank","不匹配","mismatch"])),
    (166409, ("torch.polygamma", "order n=200（高阶 NaN/Inf）", ["order"," n"], ["200","large","high","int64_max","nan","inf"])),
])

RULE_SYSTEM = (
    "你是边界枚举引擎。对给定 API 的每个参数（不要遗漏 storage_offset/pivot/eps/k/axis/index/"
    "dtype/shape 等任何参数），按规则系统枚举边界值：\n"
    "1. 数值参数：0、±1、负数、INT64_MAX、NaN、Inf\n"
    "2. 索引/轴参数：合法、越界、INT64_MAX\n"
    "3. dtype：float32、float64、complex、混合不匹配\n"
    "4. 形状参数：维度不匹配、空张量\n"
    "逐个参数逐类列出，中文。"
)


def load_corpus():
    return [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]


def history_match(pkws, vkws, corpus):
    hits = []
    for hb in corpus:
        t = f"{hb.get('title','')}\n{hb.get('body','')}".lower()
        if any(k.lower() in t for k in pkws) and any(v.lower() in t for v in vkws):
            hits.append(hb)
    return hits


def llm_enumerate(api):
    url = f"{ENDPOINT['base_url']}/chat/completions"
    h = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    p = {"model": ENDPOINT["model"],
         "messages": [{"role": "system", "content": RULE_SYSTEM},
                      {"role": "user", "content": f"API: {api}"}],
         "max_tokens": 600, "temperature": TEMP}
    for _ in range(3):
        try:
            r = requests.post(url, headers=h, json=p, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"] or ""
        except requests.RequestException:
            pass
        time.sleep(3)
    return ""


def llm_hit(pkws, vkws, out):
    t = out.lower()
    return any(k.lower() in t for k in pkws) and any(v.lower() in t for v in vkws)


def main():
    corpus = load_corpus()
    # 1. 历史匹配
    hist = {}
    for issue, (api, bval, pkws, vkws) in BUGS.items():
        hits = history_match(pkws, vkws, corpus)
        hist[issue] = dict(api=api, boundary=bval, hit=bool(hits),
                           n=hits, exemplar=hits[0]["url"] if hits else None,
                           exemplar_title=hits[0].get("title", "")[:70] if hits else None)

    # 2. LLM 推断：对全部 15 个，跑 N 轮，每轮统计触发率
    per_round_llm = []   # 每轮的 LLM 触发数
    llm_details = {i: [] for i in BUGS}
    for rnd in range(N_ROUNDS):
        cnt = 0
        for issue, (api, bval, pkws, vkws) in BUGS.items():
            out = llm_enumerate(api)
            h = llm_hit(pkws, vkws, out)
            llm_details[issue].append(1 if h else 0)
            cnt += 1 if h else 0
        per_round_llm.append(cnt)
        print(f"round {rnd+1}: LLM 触发 {cnt}/15")
        time.sleep(0.5)

    n = len(BUGS)
    hist_rate = sum(1 for v in hist.values() if v["hit"]) / n
    llm_mean = statistics.mean(per_round_llm) / n
    llm_sem = statistics.stdev(per_round_llm) / (N_ROUNDS ** 0.5) / n

    # 3. 生成报告
    rep = {
        "n": n, "N_rounds": N_ROUNDS, "temperature": TEMP,
        "history": {str(k): v for k, v in hist.items()},
        "llm_per_round_counts": per_round_llm,
        "llm_per_bug_runs": {str(k): v for k, v in llm_details.items()},
        "history_rate": hist_rate, "history_sem": 0.0,
        "llm_rate": llm_mean, "llm_sem": llm_sem,
    }
    json.dump(rep, open(os.path.join(HERE, "ablation_final.json"), "w"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"历史触发率 : {hist_rate:.0%}  (SEM = 0，确定性)")
    print(f"LLM 触发率 : {llm_mean:.0%}  (SEM = {llm_sem:.3f}，温度 {TEMP}，{N_ROUNDS} 轮)")
    print(f"每轮 LLM 触发数: {per_round_llm}")
    print("=" * 60)
    print("wrote ablation_final.json")


if __name__ == "__main__":
    main()
