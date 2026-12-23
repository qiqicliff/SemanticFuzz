#!/bin/bash
# SF PT m_ 变体独立物化器（LLM only）：为全部 __c0 目录物化 m_ 变体，
# 完成后解除这些目录的融合标记（下次 SF run 兜底提交时重新融合执行含 m_）。
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
PROG=/path/to/work/2026/SF/r2/work/full/sf/pytorch/mutated_codes_pytorch

python_one() {
$P - "$1" "$2" "$3" <<'PYEOF'
import sys, os, json, glob
mode, prog, orig = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, '/path/to/work/2026/SF/src')
if mode == 'check':
    import mirror_mutator
    print("imports ok", flush=True)
elif mode == 'run':
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import mirror_mutator
    dir_map = json.load(open(orig)) if os.path.exists(orig) else {}
    todo = []
    for d in sorted(glob.glob(os.path.join(prog, '*__c0'))):
        name = os.path.basename(d)
        if any(fn.startswith('m_') for fn in os.listdir(d)):
            continue
        api = dir_map.get(name) or name.rsplit('__', 1)[0].replace('_', '.')
        seed_p = os.path.join(d, '0_seed.py')
        if os.path.exists(seed_p):
            code = open(seed_p, encoding='utf-8', errors='replace').read()
        else:
            pys = [f for f in os.listdir(d) if f.endswith('.py')]
            if not pys:
                continue
            big = max(pys, key=lambda f: os.path.getsize(os.path.join(d, f)))
            code = open(os.path.join(d, big), encoding='utf-8', errors='replace').read()
        todo.append((name, api, d, code))
    print(f"[mm] 待物化目录: {len(todo)}", flush=True)
    n_done = n_var = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(mirror_mutator.mirror_mutate_api, api, code, d,
                          '/tmp/mm_noexec', framework='pytorch'): name
                for name, api, d, code in todo}
        for f in as_completed(futs):
            n_done += 1
            try:
                n_var += f.result() or 0
            except Exception:
                pass
            if n_done % 100 == 0:
                print(f"[mm] 进度 {n_done}/{len(todo)} 变体={n_var}", flush=True)
    print(f"[mm] 全部完成: 目录={n_done} 变体={n_var}", flush=True)
    n_refuse = 0
    for name, api, d, code in todo:
        fup = os.path.join(d, '__fused__.py')
        if os.path.exists(fup):
            os.unlink(fup); n_refuse += 1
    print(f"[mm] 已解除 {n_refuse} 个融合标记", flush=True)
    print("MM_ALL_DONE", flush=True)
PYEOF
}

python_one check "$PROG" "/path/to/work/2026/SF/r2/work/full/sf/pytorch/dir_map.json"
python_one run "$PROG" "/path/to/work/2026/SF/r2/work/full/sf/pytorch/dir_map.json"
echo "MM_SCRIPT_DONE"
