#!/bin/bash
# 四方法并行入口（SF 不包含），默认 fp16 提速档、四条 tqdm 进度条。
#
# 用法:
#   bash scripts/run_parallel4.sh all full                 # 先 PT 再 TF
#   bash scripts/run_parallel4.sh pytorch full             # 只 PT
#   bash scripts/run_parallel4.sh tensorflow full          # 只 TF
#   bash scripts/run_parallel4.sh pytorch smoke --sample 10
#   bash scripts/run_parallel4.sh all full --fresh
#
# 兼容旧写法: 第一个参数不是 lib 时按 tag 处理（lib=pytorch）。
# 建议后台/tmux 运行:
#   nohup bash scripts/run_parallel4.sh all full > work/logs/parallel4_all.log 2>&1 &
#   tmux new -s r2all 'bash scripts/run_parallel4.sh all full'
set -u
R2=$(cd "$(dirname "$0")/.." && pwd)
PY=${R2_PYTHON:-/path/to/.conda/envs/FreeFuzz/bin/python}

LIB=pytorch
if [ $# -gt 0 ]; then
  case "$1" in
    pytorch|tensorflow|all) LIB=$1; shift;;
  esac
fi
TAG=${1:-full}; shift || true

if [ "$LIB" = "all" ]; then
  for L in pytorch tensorflow; do
    echo "===== parallel4: $L / $TAG ====="
    bash "$0" "$L" "$TAG" "$@" || echo "[parallel4] $L 有失败，继续下一个库"
  done
  exit 0
fi

exec "$PY" "$R2/r2.py" multi --lib "$LIB" --tag "$TAG" --fp16-titan "$@"
