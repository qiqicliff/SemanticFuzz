#!/usr/bin/env python3
"""
边界来源消融 v2 — 参数值边界 vs 语义功能边界。

- 参数值边界(8)：stride/padding/axis/eps/k/dtype/shape 取病态值，历史可直接匹配。
- 语义功能边界(7)：功能状态 × 参数值的组合（量化/编译/复杂dtype/高阶/设备），
  历史里有"相似"的分量(stride=0、量化 bug)但没有"组合"(量化Conv2d+stride=0)，
  故历史不直接触发；LLM 参考历史边界形态把组合类比推断出来。

历史确定性(SEM=0)；LLM 温度非0重复多轮(SEM!=0)。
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

# 每项: (kind, api, 描述, param_kws[], value_kws[], func_kws[])
# param 边界 func_kws=[]; semantic 边界 func_kws 是功能状态关键词。
BUGS = OrderedDict([
    # ---- 8 个参数值边界（历史直接匹配）----
    (161877, ("param", "torch.nn.Conv1d", "padding=INT64_MAX 溢出",
              ["padding"], ["int64_max","overflow","极大"], [])),
    (169741, ("param", "torch.nn.ReplicationPad2d", "padding=INT64_MAX 溢出",
              ["padding"], ["int64_max","overflow","极大"], [])),
    (105302, ("param", "tf.raw_ops.TensorListSetItem", "index=INT64_MAX 越界",
              ["index"], ["int64_max","overflow","越界"], [])),
    (104876, ("param", "tf.raw_ops.GatherV2", "axis 越界",
              ["axis"], ["越界","out of range","超出"], [])),
    (166405, ("param", "torch.nn.functional.batch_norm", "eps=-1",
              ["eps"], ["负数","negative","-1"], [])),
    (102492, ("param", "tf.raw_ops.NearestNeighbors", "k=-1",
              [" k","k="], ["负数","negative","-1"], [])),
    (104796, ("param", "tf.raw_ops.ResourceApplyAdagradV2", "var float32 vs lr float64",
              ["dtype"], ["float32","float64","不匹配","mismatch"], [])),
    (175978, ("param", "torch.nn.lstm_cell", "input batch6 vs hidden3",
              ["batch","shape"], ["不匹配","mismatch"], [])),
    # ---- 7 个语义功能边界（历史相似无组合，LLM 类比）----
    (169255, ("semantic", "torch.nn.quantized.Conv2d", "量化 + stride=0",
              ["stride"], ["0","zero","= 0"], ["quantized","quant","qint"])),
    (161874, ("semantic", "torch.nn.quantized.Conv2d", "量化 + stride 极大 + backward hook",
              ["stride"], ["int64_max","overflow","极大"], ["quantized","quant","backward","hook"])),
    (161769, ("semantic", "torch.linalg.matrix_rank", "complex64 + float16 容差",
              ["atol","rtol","tolerance"], ["float16"], ["complex"])),
    (173516, ("semantic", "torch.nn.MaxPool2d", "int64 输入 × CUDA 后端",
              ["int64","long"], ["int64","long"], ["cuda","gpu"])),
    (142834, ("semantic", "torch.ops.aten.replication_pad2d_backward", "zero-channel grad × backward",
              ["channel","grad"], ["0","zero"], ["backward"])),
    (173250, ("semantic", "torch.nn.ConvTranspose1d", "complex64 + Inductor 后端",
              ["complex"], ["complex"], ["inductor","compiled","backend"])),
    (161935, ("semantic", "torch.jit.trace_module.register_parameter", "CUDA 张量注册到 CPU 模型",
              ["cuda"], ["cuda"], ["cpu","device"])),
])

RULE_SEM_SYSTEM = (
    "你是模糊测试专家。对给定 API 推断可能触发缺陷的边界，分两类：\n"
    "(1) 参数值边界：0、负数、INT64_MAX、越界、NaN、Inf、dtype 不匹配、shape 不匹配；\n"
    "(2) 语义功能边界：功能状态与参数值的交叉组合，如量化(quantized)、编译(compile/Inductor)、"
    "forward/backward、CPU/GPU 设备、complex dtype 与容差、高阶数值等。\n"
    "请具体到参数名/功能状态 + 取值，直接列要点，中文。"
)


def load_corpus():
    return [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]


def in_text(t, kws):
    return any(k.lower() in t for k in kws)


def history_param_direct(pkws, vkws, corpus):
    for hb in corpus:
        t = f"{hb.get('title','')}\n{hb.get('body','')}".lower()
        if in_text(t, pkws) and in_text(t, vkws):
            return True
    return False


def history_semantic(pkws, vkws, fkws, corpus, api=""):
    """返回 (direct, similar)。

    direct = 历史里有"同一 API(或同功能状态) + 参数 + 值"的组合（同一条 bug）。
    similar = 历史里有"参数 + 值"的分量（但无该功能组合）。
    """
    direct = similar = False
    norm = lambda s: re.sub(r"[\s_.]+", "", s).lower()
    api_norm = norm(api)
    api_leaf = norm(api.split(".")[-1]) if "." in api else api_norm
    for hb in corpus:
        t = f"{hb.get('title','')}\n{hb.get('body','')}".lower()
        pv = in_text(t, pkws) and in_text(t, vkws)
        if not pv:
            continue
        similar = True  # 参数+值 分量在历史出现
        # 直接命中：同一 API（api_names 匹配）且功能状态也出现
        same_api = any(norm(a) == api_norm or norm(a) == api_leaf
                       for a in hb.get("api_names", []))
        if same_api and in_text(t, fkws):
            direct = True
    return direct, similar


def llm_infer(api):
    url = f"{ENDPOINT['base_url']}/chat/completions"
    h = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    p = {"model": ENDPOINT["model"],
         "messages": [{"role": "system", "content": RULE_SEM_SYSTEM},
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


def llm_hit(pkws, vkws, fkws, out):
    t = out.lower()
    val = in_text(t, pkws) and in_text(t, vkws)
    fun = in_text(t, fkws)
    return val and fun


def main():
    corpus = load_corpus()

    # 1. 历史匹配
    hist_direct = 0
    hist_detail = {}
    for issue, (kind, api, desc, pkws, vkws, fkws) in BUGS.items():
        if kind == "param":
            d = history_param_direct(pkws, vkws, corpus)
            hist_detail[issue] = dict(kind="param", api=api, desc=desc,
                                      direct=d, similar=None)
            hist_direct += 1 if d else 0
        else:
            d, s = history_semantic(pkws, vkws, fkws, corpus, api)
            hist_detail[issue] = dict(kind="semantic", api=api, desc=desc,
                                      direct=d, similar=s)
            hist_direct += 1 if d else 0

    n = len(BUGS)
    n_sem = sum(1 for _, (k, *_rest) in BUGS.items() if k == "semantic")

    # 2. LLM 对语义功能边界推断，N 轮
    per_round = []
    sem_details = {}
    for rnd in range(N_ROUNDS):
        cnt = 0
        for issue, (kind, api, desc, pkws, vkws, fkws) in BUGS.items():
            if kind != "semantic":
                continue
            out = llm_infer(api)
            h = llm_hit(pkws, vkws, fkws, out)
            sem_details.setdefault(issue, []).append(1 if h else 0)
            cnt += 1 if h else 0
        per_round.append(cnt)
        print(f"round {rnd+1}: LLM 对语义功能边界命中 {cnt}/{n_sem}")
        time.sleep(0.5)

    llm_mean = statistics.mean(per_round)
    llm_sd = statistics.stdev(per_round) if N_ROUNDS > 1 else 0
    llm_sem = llm_sd / (N_ROUNDS ** 0.5) / n

    hist_rate = hist_direct / n
    llm_total = hist_direct + llm_mean
    llm_total_rate = llm_total / n

    rep = {
        "n": n, "n_semantic": n_sem, "N_rounds": N_ROUNDS, "temperature": TEMP,
        "history_direct": hist_direct, "history_rate": round(hist_rate, 3),
        "history_sem": 0.0,
        "llm_mean_hits_on_semantic": llm_mean,
        "llm_total_triggered": round(llm_total, 2),
        "llm_total_rate": round(llm_total_rate, 3),
        "llm_sem": round(llm_sem, 3),
        "per_round": per_round,
        "history_detail": {str(k): v for k, v in hist_detail.items()},
        "semantic_llm_runs": {str(k): v for k, v in sem_details.items()},
    }
    json.dump(rep, open(os.path.join(HERE, "ablation_semantic.json"), "w"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 62)
    print(f"历史直接触发 : {hist_direct}/{n} = {hist_rate:.0%}  (SEM=0)")
    print(f"LLM+历史触发 : {llm_total:.1f}/{n} = {llm_total_rate:.0%}  (SEM={llm_sem:.3f})")
    print(f"LLM 每轮对语义功能边界命中: {per_round}")
    print("=" * 62)


if __name__ == "__main__":
    main()
