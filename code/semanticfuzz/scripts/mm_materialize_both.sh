#!/bin/bash
# m_ 变体独立物化器（两库）：为缺 m_*.py 的 __c0 目录物化三类 Mirror 变体。
# 只物化（LLM），不提交执行；执行由随后的 SF run 兜底提交完成。
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work

$P - "$W" <<'PYEOF'
import sys, os, json, glob, time
from concurrent.futures import ThreadPoolExecutor, as_completed
W = sys.argv[1] if len(sys.argv) > 1 else '/path/to/work/2026/SF/r2/work'
sys.path.insert(0, '/path/to/work/2026/SF/src')
import fused_fuzz
fused_fuzz.submit_fused = lambda *a, **k: None   # 物化阶段禁用执行（防无覆盖率执行污染 resume）
import mirror_mutator

def dirs_needing(lib):
    prog = os.path.join(W, 'full', 'sf', lib, f'mutated_codes_{lib}')
    dm = os.path.join(W, 'full', 'sf', lib, 'dir_map.json')
    dir_map = json.load(open(dm)) if os.path.exists(dm) else {}
    seeds = os.path.join(W, 'full', 'sf', lib, 'seeds')
    seed_of = {}
    if os.path.isdir(seeds):
        for base, dirs, fns in os.walk(seeds):
            api = os.path.basename(base)
            pys = sorted(f for f in fns if f.endswith('.py'))
            if pys:
                seed_of.setdefault(api, os.path.join(base, pys[0]))
    todo = []
    for d in sorted(glob.glob(os.path.join(prog, '*__c0'))):
        name = os.path.basename(d)
        if any(fn.startswith('m_') for fn in os.listdir(d)):
            continue
        api = dir_map.get(name) or name.rsplit('__', 1)[0].replace('_', '.')
        seed_file = seed_of.get(api)
        if seed_file and os.path.exists(seed_file):
            code = open(seed_file, encoding='utf-8', errors='replace').read()
        else:
            pys = [f for f in os.listdir(d) if f.endswith('.py')]
            if not pys:
                continue
            big = max(pys, key=lambda f: os.path.getsize(os.path.join(d, f)))
            code = open(os.path.join(d, big), encoding='utf-8', errors='replace').read()
        todo.append((name, api, d, code))
    return todo

def work(item, lib):
    name, api, d, code = item
    try:
        return mirror_mutator.mirror_mutate_api(api, code, d, '/tmp/mm_noexec',
                                                framework='pytorch' if lib == 'pytorch' else 'tensorflow')
    except Exception as e:
        print(f"[mm] {lib}/{name} 失败: {type(e).__name__}: {str(e)[:80]}", flush=True)
        return 0

total_dirs = total_var = 0
t0 = time.time()
for lib, imp in (('pytorch', 'import torch'), ('tensorflow', 'import tensorflow as tf')):
    todo = dirs_needing(lib)
    print(f"[mm] {lib}: 待物化目录 {len(todo)}", flush=True)
    if not todo:
        continue
    n_done = n_var = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(work, it, lib): it[0] for it in todo}
        for f in as_completed(futs):
            n_done += 1
            try:
                n_var += f.result() or 0
            except Exception:
                pass
            if n_done % 100 == 0:
                print(f"[mm] {lib} 进度 {n_done}/{len(todo)} 变体={n_var}", flush=True)
    total_dirs += n_done
    total_var += n_var
    print(f"[mm] {lib} 完成: 目录={n_done} 变体={n_var}", flush=True)

# 解除已物化目录的融合标记 → 下次 SF run 兜底提交重新融合执行
import re as _re
pat = _re.compile(r'quantiz|sparse|distribut|tpu|nvidia|mps|xpu|qat|pt2e|onnx|_dynamo|profiler|autograd\.function|jit\b|^torch\.ao\.|^torch\.(onnx|fx|jit|export|package|distributed)', _re.I)
n_unfused = 0
for lib in ('pytorch', 'tensorflow'):
    prog = os.path.join(W, 'full', 'sf', lib, f'mutated_codes_{lib}')
    dm = os.path.join(W, 'full', 'sf', lib, 'dir_map.json')
    dir_map = json.load(open(dm)) if os.path.exists(dm) else {}
    for d in sorted(glob.glob(os.path.join(prog, '*__c0'))):
        name = os.path.basename(d)
        if any(fn.startswith('m_') for fn in os.listdir(d)):
            api = dir_map.get(name) or name.rsplit('__', 1)[0].replace('_', '.')
            fup = os.path.join(d, '__fused__.py')
            if os.path.exists(fup):
                os.unlink(fup); n_unfused += 1
print(f"[mm] 解除融合标记目录: {n_unfused}", flush=True)
print(f"[mm] ALL_DONE 总目录={total_dirs} 总变体={total_var} 耗时={time.time()-t0:.0f}s", flush=True)
PYEOF
setsid nohup bash /path/to/work/2026/SF/r2/scripts/mm_materialize_both.sh > /path/to/work/2026/SF/r2/work/logs/mm_both.log 2>&1 < /dev/null & disown
echo launched
