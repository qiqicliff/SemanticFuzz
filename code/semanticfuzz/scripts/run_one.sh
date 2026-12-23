#!/bin/bash
# 单独运行一个方法 + 一个库。其余参数原样传给 r2.py（--limit/--sample/--tag/--set…）
# 用法:
#   bash scripts/run_one.sh sf pytorch --sample 10 --tag smoke
#   bash scripts/run_one.sh mirrorfuzz tensorflow --tag full
set -u
R2=$(cd "$(dirname "$0")/.." && pwd)
PY=${R2_PYTHON:-/path/to/.conda/envs/FreeFuzz/bin/python}
METHOD=${1:?用法: run_one.sh <method> <lib> [--limit N|--sample N] [--tag T] [--set k=v]}
LIB=${2:?missing lib}
shift 2
exec "$PY" "$R2/r2.py" run --method "$METHOD" --lib "$LIB" "$@"
