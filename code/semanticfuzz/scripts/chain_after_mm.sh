#!/bin/bash
# 接力链 v2：等待 m_ 物化器完成 → 清理 m_ 变体的 resume 记录 → 启动 SF PT + TF
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work

echo "[chain] 等待物化器完成 $(date '+%F %T')"
while ! grep -q "ALL_DONE" "$W/logs/mm_both4.log" 2>/dev/null; do
  sleep 120
done
echo "[chain] 物化完成 $(date '+%F %T')"

# 清理 m_ 变体的 fused_results 记录：让 SF 重新融合执行 m_ 变体时
# 不被旧 resume 跳过（物化器内的提交执行无覆盖率环境，必须以覆盖率口径重跑）
$P - "$W" <<'PYEOF'
import sys, os, json, glob
W = sys.argv[1]
n_clean = 0
for d in glob.glob(os.path.join(W, 'full/sf/*/mutated_codes_*/*__c0')):
    fr = os.path.join(d, 'fused_results.jsonl')
    if not os.path.exists(fr):
        continue
    fns = os.listdir(d)
    if not any(fn.startswith('m_') for fn in fns):
        continue
    pys = sorted(fn for fn in fns
                 if fn.endswith('.py') and fn != '__fused__.py')
    m_idx = {i for i, fn in enumerate(pys) if fn.startswith('m_')}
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
    if removed:
        with open(fr, 'w', encoding='utf-8') as f:
            f.writelines(kept)
        n_clean += 1
print(f"[chain] m_ fused_results 清理: {n_clean} 目录", flush=True)
PYEOF
echo "[chain] 启动 SF 两腿 $(date '+%F %T')"

setsid nohup $P r2.py run --method sf --lib pytorch --tag full --work $W \
  --set sf_llm_workers=16 --set sf_mut_workers=4 --set sf_mirror_workers=8 \
  --set cov_workers=6 --set mem_floor_mb=24000 \
  > $W/logs/final_sf_pt_mirror.log 2>&1 < /dev/null &
sleep 2
setsid nohup $P r2.py run --method sf --lib tensorflow --tag full --work $W \
  --set sf_llm_workers=8 --set sf_mut_workers=4 --set sf_mirror_workers=8 \
  --set cov_workers=6 --set mem_floor_mb=24000 \
  > $W/logs/final_sf_tf_mirror.log 2>&1 < /dev/null &
echo "[chain] SF 两腿已启动 $(date '+%F %T')"
