#!/bin/bash
# 等首轮 Titan/FreeFuzz 补全结束后，用完整 docs 重试失败项。
set -u
R2=/path/to/work/2026/SF/r2
PY=/path/to/.conda/envs/FreeFuzz/bin/python
cd "$R2" || exit 1
while pgrep -f 'r2data.titan|r2data.freefuzz_data' >/dev/null 2>&1; do
  sleep 20
done
echo "[retry] Titan pass2 $(date '+%F %T')"
$PY -c "import sys;sys.path.insert(0,'.');from r2data import titan_seeds;titan_seeds.build('pytorch',workers=10)" \
  >> /tmp/r2_titan_seeds_pass2.log 2>&1
echo "[retry] FreeFuzz pass2 $(date '+%F %T')"
$PY -c "import sys;sys.path.insert(0,'.');from r2data import freefuzz_data;freefuzz_data.build('pytorch',workers=8)" \
  >> /tmp/r2_ff_db_pass2.log 2>&1
echo "[retry] done $(date '+%F %T')" >> /tmp/r2_retry_done.log
