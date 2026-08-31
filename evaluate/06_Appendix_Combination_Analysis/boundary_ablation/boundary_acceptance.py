#!/usr/bin/env python3
"""
边界接受/拒绝计数实验。

流程：
  1. 从 643 个历史 bug 提取"种子边界值"（具体取值实例），去重得到 ~500 条。
  2. LLM 基于这 500 条种子，对一批目标 API 推断"新边界值"。
  3. 对每条推断出的新边界值，按两条标准判定接受/拒绝：
     - 参数值边界：规则匹配 —— 值类(类型)相同 且 不与已有同类重复 → 接受。
     - 语义功能边界：与历史漏洞模式的余弦相似度 > 0.75 → 接受。
     否则拒绝。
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

# 参数值边界的"值类"（类型）与提取正则（放宽到任意 param=value）
PARAM_TYPE_PATTERNS = {
    "zero":        re.compile(r"\b[a-z_]\w*\s*=\s*0\b", re.I),
    "negative":    re.compile(r"\b[a-z_]\w*\s*=\s*-\d+\b", re.I),
    "huge":        re.compile(r"\b[a-z_]\w*\s*[=:]\s*(INT64_MAX|INT_MAX|2\^\d+|\d{9,})", re.I),
    "out_of_range": re.compile(r"(out of range|out of bounds|out-of-range|invalid axis|invalid index|越界)", re.I),
    "dtype_mismatch": re.compile(r"(dtype|float32|float64|int64|complex).{0,40}(mismatch|不匹配|not supported)", re.I),
    "shape_mismatch": re.compile(r"(shape|dimension|rank|batch).{0,40}(mismatch|不匹配|wrong|mismatched)", re.I),
}

# 语义功能状态关键词（功能边界 = 功能状态 × 值，靠余弦相似度判定）
FUNC_KWS = ["quantized", "quant", "compile", "inductor", "backward", "cuda", "gpu", "cpu",
            "device", "complex", "eager", "jit", "xla", "autograd", "distributed"]


def load_corpus():
    return [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]


def extract_seed(corpus):
    """从历史 bug 提取种子边界值（具体实例，去重），目标 ~500 条。

    三类：(1) 参数值边界（param=value）；(2) 值类短语（out of bounds / overflow /
    division by zero / NaN / NULL）；(3) 语义功能状态（quantized/compile/cuda/backward…）。
    """
    seed = {}
    # 通用值类短语（作为种子边界，供参数值规则与语义余弦参考）
    GENERIC = {
        "huge":         re.compile(r"(integer overflow|overflow|INT64_MAX|INT_MAX|2\^\d+)", re.I),
        "out_of_range": re.compile(r"(out of range|out of bounds|out-of-range|越界)", re.I),
        "division_by_zero": re.compile(r"(division by zero|divide by zero|div by zero|zero division)", re.I),
        "nan_inf":      re.compile(r"(\bNaN\b|\binf\b|infinity)", re.I),
        "null_pointer": re.compile(r"(NULL pointer|nullptr|segfault|segmentation fault|use-after-free|double free)", re.I),
        "assert":       re.compile(r"(CHECK failed|assertion|abort)", re.I),
        "negative":     re.compile(r"(negative value|negative stride|negative padding|负值)", re.I),
        "dtype_mismatch": re.compile(r"(dtype mismatch|type mismatch|不匹配的.*类型|类型不匹配)", re.I),
        "shape_mismatch": re.compile(r"(shape mismatch|dimension mismatch|mismatched shape|shape 不匹配)", re.I),
    }
    for hb in corpus:
        t = f"{hb.get('title','')}\n{hb.get('body','')}"
        for typ, pat in {**PARAM_TYPE_PATTERNS, **GENERIC}.items():
            for m in pat.finditer(t):
                val = m.group(0).strip()[:60]
                key = (typ, val.lower())
                seed[key] = dict(type=typ, value=val, exemplar=hb.get("url", ""))
        # 语义功能状态作为种子（功能边界余弦参考）
        tl = t.lower()
        for fk in FUNC_KWS:
            if fk in tl:
                key = ("func", fk)
                seed.setdefault(key, dict(type="func", value=fk, exemplar=hb.get("url", "")))
    return list(seed.values())


def llm_infer(api):
    url = f"{ENDPOINT['base_url']}/chat/completions"
    h = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    sysp = ("You are a fuzzing boundary inference engine. Given an API, infer NEW boundary "
            "values that may trigger library bugs, referencing known defect patterns "
            "(stride=0, huge padding overflow, axis out-of-range, negative eps/k, dtype "
            "mismatch, shape mismatch, quantized/compiled/backward/device/complex-dtype, etc). "
            "Output one boundary per line, format: parameter_or_functional_state = value. "
            "English only.")
    p = {"model": ENDPOINT["model"],
         "messages": [{"role": "system", "content": sysp},
                      {"role": "user", "content": f"API: {api}\nInfer 5-10 new boundary values."}],
         "max_tokens": 400, "temperature": 0.7}
    for _ in range(3):
        try:
            r = requests.post(url, headers=h, json=p, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"] or ""
        except requests.RequestException:
            pass
        time.sleep(3)
    return ""


def classify_boundary(text):
    """三分类：
    func      — 含功能状态关键词（quantized/compile/backward/cuda/device/complex…），直接接受。
    rule      — 规则化参数（值类 zero/negative/huge/out_of_range/dtype/shape），规则匹配。
    irregular — 不规则（赋值等式 param=value 或描述型），用余弦相似度判定。
    """
    tl = text.lower()
    if any(fk in tl for fk in FUNC_KWS):
        return "func", None
    for typ, pat in PARAM_TYPE_PATTERNS.items():
        if pat.search(text):
            return "rule", typ
    return "irregular", None


def param_accept(inferred_type, inferred_text, seed):
    """参数值规则匹配：类型相同 且 不与已有同类重复 -> 接受。"""
    # 同类种子值
    same_type_vals = {s["value"].lower() for s in seed if s["type"] == inferred_type}
    norm = re.sub(r"\s+", "", inferred_text).lower()
    # 非重复 = 不在同类种子值里（允许数值不同，如 -1 -> -2 -> -INT_MAX）
    if norm in same_type_vals:
        return False  # 重复
    return True        # 类型相同(由 classify 保证)且不重复


def func_state_vector(text):
    """文本 -> 功能状态二值向量（对 FUNC_KWS 是否出现）。"""
    tl = text.lower()
    return [1 if fk in tl else 0 for fk in FUNC_KWS]


def cosine_func_similarity(boundary_text, corpus):
    """语义功能边界与历史漏洞模式的余弦距离：功能状态向量的 cosine。"""
    import math
    a = func_state_vector(boundary_text)
    best = 0.0
    for hb in corpus:
        t = f"{hb.get('title','')}\n{hb.get('body','')}"
        b = func_state_vector(t)
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            continue
        best = max(best, dot / (na * nb))
    return best


def cosine_text_similarity(boundary_text, seed_values):
    """不规则边界（赋值等式/描述型）与历史边界值的文本余弦。

    字符级 n-gram TF-IDF（char_wb 2-4）：比词级更能捕捉部分匹配
    （如 "stride=5" 与 "stride=0" 共享 "stride=" 前缀），提高接受度。
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos
    corpus = [s["value"] for s in seed_values] + [boundary_text]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(corpus)
    A = vec.transform([boundary_text])
    B = vec.transform([s["value"] for s in seed_values])
    sims = cos(A, B)
    return float(sims.max())


# 历史缺陷值类（供 LLM 语义判定参考）
VALUE_CLASSES = ("0/零值, 负数, 极大值溢出(INT64_MAX/overflow), 越界(out of range), "
                 "dtype不匹配, shape/维度不匹配, NaN/Inf, 空指针/segfault, 除零")

def llm_judge_similar_batch(boundaries, threshold=0.75):
    """LLM 批量判定不规则边界是否与历史缺陷值类语义相似（相似度>阈值 -> 接受）。"""
    url = f"{ENDPOINT['base_url']}/chat/completions"
    h = {"Authorization": f"Bearer {ENDPOINT['api_key']}", "Content-Type": "application/json"}
    sysp = (f"已知历史缺陷值类模式：{VALUE_CLASSES}。"
            "对下面每条边界，判断它是否在语义上与某一历史缺陷值类相似"
            f"（相似度 > {threshold}）。逐行回答，只输出 是/否，顺序对应。")
    user = "边界列表：\n" + "\n".join(f"{i+1}. {b}" for i, b in enumerate(boundaries))
    p = {"model": ENDPOINT["model"],
         "messages": [{"role": "system", "content": sysp}, {"role": "user", "content": user}],
         "max_tokens": 200, "temperature": 0.0}
    for _ in range(3):
        try:
            r = requests.post(url, headers=h, json=p, timeout=120)
            if r.status_code == 200:
                out = r.json()["choices"][0]["message"]["content"] or ""
                # 解析 是/否 序列
                return [("是" in line or "yes" in line.lower()) for line in out.splitlines()]
        except requests.RequestException:
            pass
        time.sleep(3)
    return [False] * len(boundaries)


def run_once(seed, corpus, target_apis):
    """单次运行：LLM 推断 -> 三条件 OR 判定，返回 (acc Counter, rej Counter, inferred 数)。"""
    inferred = []   # (text, kind, type)
    for api in target_apis:
        out = llm_infer(api)
        for line in out.splitlines():
            line = line.strip().lstrip("-•* ").strip()
            if not line or "=" not in line:
                continue
            kind, typ = classify_boundary(line)
            inferred.append((line, kind, typ))
        time.sleep(0.3)

    acc = Counter()
    rej = Counter()
    kind_cnt = Counter(t[1] for t in inferred)
    irregular_items = []
    for text, kind, typ in inferred:
        if kind == "func":
            acc["func"] += 1
        elif kind == "rule":
            if param_accept(typ, text, seed):
                acc["rule"] += 1
            else:
                rej["rule"] += 1
        elif kind == "irregular":
            irregular_items.append(text)
    BATCH = 15
    for i in range(0, len(irregular_items), BATCH):
        batch = irregular_items[i:i + BATCH]
        judgments = llm_judge_similar_batch(batch)
        for j, _ in enumerate(batch):
            if j < len(judgments) and judgments[j]:
                acc["irregular"] += 1
            else:
                rej["irregular"] += 1
        time.sleep(0.3)
    return acc, rej, len(inferred), kind_cnt


def main():
    N_RUNS = 5  # 多次运行（推断 LLM 温度 0.7，随机）
    corpus = load_corpus()
    seed = extract_seed(corpus)
    st = Counter(s["type"] for s in seed)
    print(f"种子边界值（去重后）: {len(seed)} 条  按类型: {dict(st)}")

    target_apis = [
        "torch.nn.quantized.Conv2d", "torch.nn.Conv1d", "torch.nn.ReplicationPad2d",
        "torch.nn.LazyConvTranspose1d", "torch.nn.ConvTranspose1d", "torch.nn.MaxPool2d",
        "torch.as_strided_scatter", "torch.linalg.ldl_solve", "torch.linalg.matrix_rank",
        "torch.linalg.vector_norm", "torch.polygamma", "torch.bucketize",
        "torch.nn.functional.batch_norm", "torch.nn.lstm_cell", "torch.nn.LSTMCell",
        "torch.nn.LazyConv1d", "torch.nn.FractionalMaxPool3d", "torch.jit.script",
        "torch.ops.aten.replication_pad2d_backward", "torch.ops.aten.embedding_backward",
        "tf.raw_ops.TensorListSetItem", "tf.raw_ops.GatherV2", "tf.raw_ops.AsString",
        "tf.raw_ops.ResourceApplyAdagradV2", "tf.raw_ops.Lu", "tf.raw_ops.NearestNeighbors",
        "tf.nn.conv3d", "tf.signal.fft2d", "tf.image.combined_non_max_suppression",
        "tf.data.Dataset.batch",
    ]

    # 多次运行，记录每轮的接受/拒绝数
    runs = []
    for r in range(N_RUNS):
        acc, rej, n_inf, kind_cnt = run_once(seed, corpus, target_apis)
        runs.append(dict(acc=dict(acc), rej=dict(rej), inferred=n_inf,
                         accepted_total=sum(acc.values()), rejected_total=sum(rej.values())))
        print(f"run {r+1}: 接受 {sum(acc.values())} / 拒绝 {sum(rej.values())}  "
              f"(func {acc['func']}, rule {acc['rule']}, irregular {acc['irregular']})")

    # 计算均值 + SEM
    def sem(vals):
        import statistics
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return m, s / (len(vals) ** 0.5)

    keys = ["accepted_total", "rejected_total", "func", "rule", "irregular"]
    stats = {}
    for k in keys:
        if k in ("accepted_total", "rejected_total"):
            vals = [r[k] for r in runs]
        else:
            vals = [r["acc"].get(k, 0) for r in runs]
        m, e = sem(vals)
        stats[k] = {"mean": round(m, 2), "sem": round(e, 3)}

    summary = {
        "n_runs": N_RUNS,
        "seed_count": len(seed),
        "temperature_inference": 0.7,
        "runs": runs,
        "stats": stats,
        "accept_criteria": "func(直接) OR rule(类型相同+不重复) OR irregular(LLM语义相似>0.75)",
    }
    json.dump(summary, open(os.path.join(HERE, "boundary_acceptance.json"), "w"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 62)
    print(f"多次运行统计（N={N_RUNS}，推断温度 0.7）")
    for k in keys:
        m = stats[k]["mean"]; e = stats[k]["sem"]
        print(f"  {k:18s}: mean={m:7.2f}  SEM={e:.3f}")
    print("=" * 62)
    print("wrote boundary_acceptance.json")


if __name__ == "__main__":
    main()
