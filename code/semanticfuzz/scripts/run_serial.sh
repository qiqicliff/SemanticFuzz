#!/bin/bash
# 兼容旧入口：只跑一个库的串型测试。
# 实际实现见 run_all_serial.sh（方法顺序 titanfuzz→freefuzz→mirrorfuzz→dfuzz→sf，
# SF 永远最后）。用法与 run_all_serial.sh 完全相同：
#   bash scripts/run_serial.sh pytorch full
#   bash scripts/run_serial.sh pytorch smoke --sample 10
exec bash "$(cd "$(dirname "$0")" && pwd)/run_all_serial.sh" "$@"
