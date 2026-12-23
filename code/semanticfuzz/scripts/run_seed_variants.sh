#!/bin/bash
# 种子变体轮次：PT + TF 双双重跑（每参数分区 3 个语义变体种子）
# 前置：小规模 vtest 已验证通过
# 用法：bash scripts/run_seed_variants.sh [pytorch|tensorflow|all]
set -u
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
WHICH=${1:-all}

echo "[sv] $(date '+%F %T') 目标: $WHICH"
echo "[sv] 步骤: 杀旧跑 → 清阶段状态 → 重跑（generate 3 变体 + mutate + mirror + 覆盖率）"

# 杀掉旧的 SF 运行（避免双实例）
for pat in 'method sf --lib pytorch' 'method sf --lib tensorflow'; do
  for pid in $(ps -eo pid,cmd | grep "$pat" | grep -v grep | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null
  done
done
sleep 2
find "$W/full/sf" -name '.lock' -o -name 'heartbeat*' -exec rm -f {} \; 2>/dev/null
echo "[sv] 旧跑已清理"

run_pt() {
  echo "[sv] $(date '+%T') 清 PT generate/mutate 状态"
  $P - <<'PYEOF'
import json
p = '/path/to/work/2026/SF/r2/work/full/sf/pytorch/state.json'
st = json.load(open(p))
for k in ('generate', 'mutate'):
    st['globals'][k] = {'status': 'pending'}
json.dump(st, open(p, 'w'), ensure_ascii=False, indent=1)
print('PT: generate/mutate -> pending')
PYEOF
  rm -f "$W/full/sf/pytorch/.lock" "$W/full/sf/pytorch/heartbeat"
  setsid nohup $P r2.py run --method sf --lib pytorch --tag full --work $W \
    --set sf_llm_workers=16 --set sf_mut_workers=4 --set sf_mirror_workers=8 \
    --set sf_mut_seed_workers=8 --set sf_gen_variants=3 \
    --set cov_workers=6 --set mem_floor_mb=24000 \
    > "$W/logs/sv_pt.log" 2>&1 < /dev/null &
  echo "[sv] PT 已启动 -> $W/logs/sv_pt.log"
}

run_tf() {
  echo "[sv] $(date '+%T') 清 TF decompose/combos/partition/generate/mutate 状态（重建管线）"
  $P - <<'PYEOF'
import json
p = '/path/to/work/2026/SF/r2/work/full/sf/tensorflow/state.json'
st = json.load(open(p))
for k in ('decompose', 'combos', 'partition', 'generate', 'mutate'):
    st['globals'][k] = {'status': 'pending'}
json.dump(st, open(p, 'w'), ensure_ascii=False, indent=1)
print('TF: decompose/combos/partition/generate/mutate -> pending')
PYEOF
  rm -f "$W/full/sf/tensorflow/.lock" "$W/full/sf/tensorflow/heartbeat"
  setsid nohup $P r2.py run --method sf --lib tensorflow --tag full --work $W \
    --set sf_llm_workers=8 --set sf_mut_workers=4 --set sf_mirror_workers=8 \
    --set sf_mut_seed_workers=8 --set sf_gen_variants=3 \
    --set cov_workers=6 --set mem_floor_mb=24000 \
    > "$W/logs/sv_tf.log" 2>&1 < /dev/null &
  echo "[sv] TF 已启动 -> $W/logs/sv_tf.log"
}

case "$WHICH" in
  pytorch) run_pt ;;
  tensorflow) run_tf ;;
  all) run_pt; sleep 2; run_tf ;;
  *) echo "用法: $0 [pytorch|tensorflow|all]"; exit 1 ;;
esac

echo "[sv] 完成 $(date '+%F %T')"
echo "[sv] 实时进度:"
echo "  tail -f $W/logs/sv_pt.log    # PT 管线 tqdm + 覆盖率"
echo "  tail -f $W/logs/sv_tf.log    # TF 管线 tqdm + 覆盖率"
