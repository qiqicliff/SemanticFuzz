#!/bin/bash
# 四条已融合腿的覆盖率重建（合并文件上回放，快）
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
run() {
  echo "[cov] $1/$2 start $(date '+%T')"
  $P r2.py coverage --method "$1" --lib "$2" --tag full --work "$W" \
    --rebuild --set cov_workers=6 --set mem_floor_mb=24000 \
    > "work/logs/covrebuild_$1_$2.log" 2>&1
  echo "[cov] $1/$2 done rc=$? $(date '+%T')"
}
run dfuzz tensorflow
run dfuzz pytorch
run titanfuzz pytorch
run mirrorfuzz pytorch
echo "ALL_COV_DONE $(date '+%T')"
