#!/usr/bin/env python
"""把本轮 SF 腿的 help/extract/partition 复制到纯 LLM 腿（同轮公平输入：

  * 语义模板信息 = SF 的 partition.jsonl（init_code/参数类型/功能交互/语法约束）
    即 SF 生成阶段使用的同一份语义模板；
  * help.jsonl/extract.jsonl 一并复制并标记 help/extract 完成（不重跑语义阶段）。
"""
import argparse, json, os, shutil, time


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lib", required=True)
    a = ap.parse_args()
    marker = os.path.join(a.dst, ".prepop_from_sf.done")
    if os.path.exists(marker):
        print(f"[prepop] {a.dst} 已预置，跳过")
        return 0
    files = ("help.jsonl", "extract.jsonl", "partition.jsonl")
    for fn in files:
        sp = os.path.join(a.src, fn)
        if not os.path.exists(sp):
            raise SystemExit(f"[prepop] 源腿缺 {sp}")
    os.makedirs(a.dst, exist_ok=True)
    for fn in files:
        sp, dp = os.path.join(a.src, fn), os.path.join(a.dst, fn)
        if not os.path.exists(dp):
            shutil.copy2(sp, dp)
    st_path = os.path.join(a.dst, "state.json")
    st = load_json(st_path, None) or {}
    st.setdefault("method", a.method)
    st["lib"] = a.lib
    st.setdefault("created", now_str())
    st["updated"] = now_str()
    G = st.setdefault("globals", {})
    for name in ("help", "extract"):
        G[name] = {"status": "done", "t": now_str(),
                   "note": f"prepopulated from {a.src}"}
    st.setdefault("apis", {})
    st.setdefault("counters", {})
    save_json(st_path, st)
    with open(marker, "w", encoding="utf-8") as f:
        f.write(now_str() + "\n")
    print(f"[prepop] {a.dst} <- {a.src}（help/extract/partition）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
