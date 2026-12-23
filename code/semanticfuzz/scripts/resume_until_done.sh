#!/bin/bash
# 断点续跑监督 v2：两条车道错峰恢复未完成腿，直到 attempted==planned。
#   车道 A（LLM ≤6）：MirrorFuzz PT → MirrorFuzz TF
#   车道 B（LLM 0）　：TitanFuzz PT → TitanFuzz TF
# 已在跑的 DFuzz PT(12) + DFuzz TF(12) 不受影响；全端点峰值 = 24+6 = 30 ≤ 32，
# 且网关信号量 32 兜底。run_leg 为阻塞式；若腿已在运行则等待，绝不重复拉起。
set -u
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
MAXROUND=${MAXROUND:-6}

count_done() {
  python3 - "$1" "$2" <<'PYEOF'
import json, os, sys
p = f"work/full/{sys.argv[1]}/{sys.argv[2]}/result.json"
print(-1) if not os.path.exists(p) else print(json.load(open(p)).get("apis_attempted", 0))
PYEOF
}

count_planned() {
  python3 - "$1" "$2" <<'PYEOF'
import json, os, sys
p = f"work/full/{sys.argv[1]}/{sys.argv[2]}/manifest.json"
try:
    print(json.load(open(p)).get("apis_planned", 10**9))
except Exception:
    print(10**9)
PYEOF
}

leg_running() { pgrep -f "r2.py run --method $1 --lib $2( |$)" >/dev/null 2>&1; }

run_leg() { # $1=method $2=lib $3=extra $4=logtag（阻塞直到腿结束）
  while leg_running "$1" "$2"; do
    echo "[sup] $(date '+%F %T') $1/$2 已在运行，等待其结束..."
    sleep 60
  done
  echo "[sup] $(date '+%F %T') 启动 $1/$2"
  $P r2.py run --method "$1" --lib "$2" --tag full --work "$W" $3 \
    > "work/logs/sup_$4.log" 2>&1
  echo "[sup] $(date '+%F %T') 结束 $1/$2 rc=$?"
}

lane_a() { # Mirror PT -> Mirror TF（LLM 6）
  local round=1
  while [ $round -le $MAXROUND ]; do
    local a p; a=$(count_done mirrorfuzz pytorch); p=$(count_planned mirrorfuzz pytorch)
    if [ "$a" -ge "$p" ] 2>/dev/null; then echo "[laneA] Mirror PT 完成 ($a/$p)"; break; fi
    run_leg mirrorfuzz pytorch "--set mirrorfuzz_shards=6 --set cov_workers=2 --set mem_floor_mb=24000" mirrorPT_r$round
    round=$((round+1))
  done
  round=1
  while [ $round -le $MAXROUND ]; do
    local a p; a=$(count_done mirrorfuzz tensorflow); p=$(count_planned mirrorfuzz tensorflow)
    if [ "$a" -ge "$p" ] 2>/dev/null; then echo "[laneA] Mirror TF 完成 ($a/$p)"; break; fi
    run_leg mirrorfuzz tensorflow "--set mirrorfuzz_shards=6 --set cov_workers=2 --set mem_floor_mb=24000" mirrorTF_r$round
    round=$((round+1))
  done
  echo "[laneA] 全部完成 $(date '+%F %T')"
}

lane_b() { # Titan PT -> Titan TF（LLM 0）
  local round=1
  while [ $round -le $MAXROUND ]; do
    local a p; a=$(count_done titanfuzz pytorch); p=$(count_planned titanfuzz pytorch)
    if [ "$a" -ge "$p" ] 2>/dev/null; then echo "[laneB] Titan PT 完成 ($a/$p)"; break; fi
    run_leg titanfuzz pytorch "--set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000" titanPT_r$round
    round=$((round+1))
  done
  round=1
  while [ $round -le $MAXROUND ]; do
    local a p; a=$(count_done titanfuzz tensorflow); p=$(count_planned titanfuzz tensorflow)
    if [ "$a" -ge "$p" ] 2>/dev/null; then echo "[laneB] Titan TF 完成 ($a/$p)"; break; fi
    run_leg titanfuzz tensorflow "--set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000" titanTF_r$round
    round=$((round+1))
  done
  echo "[laneB] 全部完成 $(date '+%F %T')"
}

lane_a &
LANE_A=$!
lane_b &
LANE_B=$!
wait $LANE_A $LANE_B
echo "[sup] 两车道全部完成 $(date '+%F %T')"
