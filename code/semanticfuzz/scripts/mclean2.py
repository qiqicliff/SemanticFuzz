import sys, os, json, glob
W = '/path/to/work/2026/SF/r2/work'
n_clean = n_unf = 0
for d in glob.glob(os.path.join(W, 'full/sf/*/mutated_codes_*/*__c0')):
    fr = os.path.join(d, 'fused_results.jsonl')
    try:
        fns = os.listdir(d)
    except OSError:
        continue
    if not any(fn.startswith('m_') for fn in fns):
        continue
    pys = sorted(fn for fn in fns if fn.endswith('.py') and fn != '__fused__.py')
    m_idx = {i for i, fn in enumerate(pys) if fn.startswith('m_')}
    if os.path.exists(fr) and m_idx:
        kept = []
        removed = 0
        for line in open(fr, encoding='utf-8', errors='replace'):
            try:
                o = json.loads(line)
                if o.get('case') in m_idx:
                    removed += 1
                    continue
            except Exception:
                pass
            kept.append(line)
        with open(fr, 'w', encoding='utf-8') as f:
            f.writelines(kept)
        if removed:
            n_clean += 1
    fup = os.path.join(d, '__fused__.py')
    if os.path.exists(fup):
        os.unlink(fup)
        n_unf += 1
print(f"[clean2] fused_results 清理目录={n_clean} 解除融合标记={n_unf}", flush=True)
print("CLEAN2_DONE", flush=True)
