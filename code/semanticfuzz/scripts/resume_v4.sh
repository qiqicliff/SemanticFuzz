#!/bin/bash
# 接力监督 v4：等 v3 退出后，无轮次上限循环续跑缺口腿直到全量
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
MAXROUND=${MAXROUND:-40}
echo "[v4] 等待 v3 退出 $(date '+%F %T')"
while pgrep -f 'resume_until_done' >/dev/null 2>&1; do sleep 60; done
echo "[v4] v3 已退出，开始接力 $(date '+%F %T')"
lane() { # $1=method $2=lib $3=extra $4=tag
  local m=$1 l=$2 x=$3 t=$4 round=1
  while [ $round -le $MAXROUND ]; do
    while pgrep -f "r2.py run --method $m --lib $l( |$)" >/dev/null 2>&1; do sleep 60; done
    local a p
    a=$(python3 - "$m" "$l" <<PYEOF
import json,os
p="work/full/$m/$l/result.json"
print(json.load(open(p)).get("apis_attempted",-1) if os.path.exists(p) else -1)
PYEOF
)
    p=$(python3 - "$m" "$l" <<PYEOF
import json,os
p="work/full/$m/$l/manifest.json"
try: print(json.load(open(p)).get("apis_planned",10**9))
except Exception: print(10**9)
PYEOF
)
    if [ "$a" -ge "$p" ] 2>/dev/null; then echo "[v4] $m/$l 完成 ($a/$p)"; break; fi
    echo "[v4] $(date '+%F %T') 启动 $m/$l round$round (att=$a/$p)"
    $P r2.py run --method "$m" --lib "$l" --tag full --work "$W" $x \
      > "work/logs/v4_${t}_r$round.log" 2>&1
    echo "[v4] $(date '+%F %T') 结束 $m/$l rc=$?"
    round=$((round+1))
  done
}
# 先跑 Titan PT（GPU 与 titan TF 错峰：等 titan TF 轮结束再起）
lane_titanpt() { lane titanfuzz pytorch "--set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000" titanpt; }
lane_mirrortf() { lane mirrorfuzz tensorflow "--set mirrorfuzz_shards=6 --set cov_workers=6 --set mem_floor_mb=24000" mirrortf; }
lane_mirrorpt() { lane mirrorfuzz pytorch "--set mirrorfuzz_shards=6 --set cov_workers=6 --set mem_floor_mb=24000" mirrorpt; }
lane_titanpt &
T1=$!
lane_mirrortf &
T2=$!
wait $T1 $T2
lane_mirrorpt
echo "[v4] 全部完成 $(date '+%F %T')"
