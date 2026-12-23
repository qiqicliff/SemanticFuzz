#!/bin/bash
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
W=/path/to/work/2026/SF/r2/work
setsid nohup $P r2.py run --method titanfuzz --lib pytorch --tag full --work $W --set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000 > work/logs/resume_titan_pt4.log 2>&1 < /dev/null &
setsid nohup $P r2.py run --method titanfuzz --lib tensorflow --tag full --work $W --set titanfuzz_fp16=1 --set titanfuzz_gpu_mem_mb_fp16=4800 --set titanfuzz_ram_per_worker_mb=8000 --set cov_workers=6 --set mem_floor_mb=24000 > work/logs/resume_titan_tf2.log 2>&1 < /dev/null &
setsid nohup $P r2.py coverage --method freefuzz --lib tensorflow --tag full --work $W --set cov_workers=6 --set mem_floor_mb=24000 > work/logs/rebuild_ff_tf2.log 2>&1 < /dev/null &
echo 3_started
