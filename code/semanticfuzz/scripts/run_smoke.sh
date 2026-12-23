#!/bin/bash
# 小数据集稳定性验证：每个方法均匀抽样 N 个 API，串型执行（SF 最后）。
# 用法: bash scripts/run_smoke.sh [lib|all] [n]
#   lib 默认 pytorch；n 默认 10；TAG 环境变量可覆盖批次名（默认 smoke）
# 实际编排委托给 run_all_serial.sh（单实例锁/跳过已完成/自动 report）。
set -u
R2=$(cd "$(dirname "$0")/.." && pwd)
LIB=${1:-pytorch}
N=${2:-10}
TAG=${TAG:-smoke}
exec bash "$R2/scripts/run_all_serial.sh" "$LIB" "$TAG" --sample "$N"
