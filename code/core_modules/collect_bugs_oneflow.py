"""OneFlow bug 收集独立进程：复用 run_oneflow.collect_bugs，短命可重启。

背景：run_oneflow 驱动长跑数小时后线程状态退化，两次在 collect_bugs
起点确定性冻结（GIL/线程僵尸），而收集 1287 个 runerror 变体需 1-2
小时。变异阶段已断点完成（mut_done.json 1663/1663），驱动无存在必要；
收集挪到本独立进程：faulthandler 留尸检栈，bugs.jsonl 逐条落盘断点，
被杀后重跑自动续收。

用法: python collect_bugs_oneflow.py   （可反复执行至完成）
"""

import faulthandler
import json
import os
import sys
import time

faulthandler.enable()                  # 崩溃时自动转储全部线程栈

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

OF_DIR = "/path/to/work/2026/SF/r1/oneflow"

import run_oneflow                     # noqa: E402  （导入即完成 config 重定向）

t0 = time.time()
stats = run_oneflow.collect_bugs()
stats["seconds"] = round(time.time() - t0, 1)
print(f"[collect] DONE {json.dumps(stats, ensure_ascii=False)}", flush=True)

with open(os.path.join(OF_DIR, "bugs_summary.json"), "w",
          encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
