"""fresh 严格对标：对 sf2 全部 API 的代表 seed 用 coverage 覆盖统计重跑。

目的（公平性关键）：union 是"叠加在39万 case 后的 +14"（偏保守）。
fresh = 从零统计 L1+L2 全部变体的独立覆盖 —— 与 MirrorFuzz 40.7%
（它也是从零跑它自己的程序）才可比。

cov_parts 已被 L1/L2 merge 消费删光 + fused_results 不含覆盖行，
唯一严格途径 = 重跑 seed case 并用 source 限定(tf)统计，逐 case 存分片。

用法（TF venv）:
    python replay_fresh.py <out_dir>
"""
import json, os, sys, time, glob

OUT = sys.argv[1] if len(sys.argv) > 1 else \
    "/path/to/work/2026/SF/r2/work/full/sf2/tensorflow"
MUT = os.path.join(OUT, "mutated")
PARTS = os.path.join(OUT, "cov_fresh_parts")
os.makedirs(PARTS, exist_ok=True)
SP = "/path/to/work/2025/DLF/cov0717/tf_e/.venv/lib/python3.10/site-packages"
# 每 API 执行的代表 case 集合：0_seed + 全部 sem_*.py + 全部 m_*.py
# （与 L1+L2 执行一致；若 m_/sem_ 已删则至少 seed）

API = sorted(os.listdir(MUT))
print(f"[fresh] 待执行 {len(API)} API", flush=True)
t0 = time.time()
import coverage
done = 0
for api in API:
    d = os.path.join(MUT, api)
    cases = sorted(x for x in os.listdir(d)
                 if x.endswith(".py") and x != "__fused__.py")
    if not cases:
        continue
    for c in cases:
        # 每次新建 Coverage 实例 -> save 到 PARTS，属"单独执行 met coverage"
        cov = coverage.Coverage(data_file=os.path.join(PARTS, f".cov_{api}"),
                             source=[SP], config_file=False)
        cov.start()
        code = open(os.path.join(d, c), encoding="utf-8", errors="replace").read()
        try:
            compile(code, c, "exec")
            exec(compile(code, c, "exec"), {})
        except BaseException:
            pass   # 异常也是覆盖（partial）
        finally:
            cov.stop()
            cov.save()
    done += 1
    if done % 300 == 0:
        print(f"[fresh] {done}/{len(API)}  {time.time()-t0:.0f}s", flush=True)
print(f"[fresh] done {done} API, wall {time.time()-t0:.0f}s", flush=True)
