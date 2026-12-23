#!/bin/bash
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
if ! pgrep -f 'method titanfuzz --lib tensorflow' >/dev/null; then
  setsid nohup $P r2.py run --method titanfuzz --lib tensorflow --tag full --work $W --set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000 > work/logs/resume_titan_tf3.log 2>&1 < /dev/null &
fi
if ! pgrep -f 'method titanfuzz --lib pytorch' >/dev/null; then
  setsid nohup $P r2.py run --method titanfuzz --lib pytorch --tag full --work $W --set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000 > work/logs/resume_titan_pt5.log 2>&1 < /dev/null &
fi
if ! pgrep -f 'method freefuzz --lib tensorflow' >/dev/null; then
  setsid nohup $P r2.py coverage --method freefuzz --lib tensorflow --tag full --work $W --set cov_workers=4 --set mem_floor_mb=24000 > work/logs/rebuild_ff_tf3.log 2>&1 < /dev/null &
fi
echo done
