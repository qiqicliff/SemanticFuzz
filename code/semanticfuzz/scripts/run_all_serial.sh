#!/bin/bash
# r2 全方法串型测试：一个方法跑完再跑下一个，**SF 永远放最后**。
#
# 用法:
#   bash scripts/run_all_serial.sh [lib|all] [tag] [options]
#
#   lib            pytorch | tensorflow | oneflow | all（默认 all）
#   tag            实验批次目录名（默认 full）
#
# options:
#   --sample N              每个方法均匀抽样 N 个 API（冒烟推荐 10）
#   --limit N               每个方法取数据集前 N 个 API
#   --apis-file F           显式 API 清单
#   --set k=v               参数覆盖（可多次，透传 r2.py run）
#   --methods a,b,c         只跑部分方法（默认全部；SF 仍强制最后）
#   --work DIR              工作根目录（默认 r2/work）
#   --force                 已完成（result.json=completed）的腿也重跑
#   --stop-on-error         某条腿失败后立即停止（默认继续下一条）
#   --no-report             结束后不自动汇总
#   --dry-run               只打印计划，不启动
#
# 行为:
#   * 严格串型：同一时刻只有一条腿在跑（每条腿还有自己的 flock 防重复）；
#   * 断点续跑：默认跳过 result.json.status=completed 的腿；
#   * 每条腿独立日志: work/logs/serial_<tag>_<method>_<lib>.log；
#   * 结束自动 r2.py report，生成 comparison.* / coverage_series.* / SVG。
set -u

R2=$(cd "$(dirname "$0")/.." && pwd)
PY=${R2_PYTHON:-/path/to/.conda/envs/FreeFuzz/bin/python}

LIB=all
TAG=full
WORK="$R2/work"
FORCE=0
STOP_ON_ERROR=0
DO_REPORT=1
DRY_RUN=0
METHODS_FILTER=""
SEL=()
SETS=()

# ---- 位置参数：lib / tag（可选，不以 -- 开头）----
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then LIB=$1; shift; fi
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then TAG=$1; shift; fi

# ---- 选项 ----
while [ $# -gt 0 ]; do
  case "$1" in
    --sample|--limit|--apis-file)
      [ $# -ge 2 ] || { echo "缺少 $1 的值"; exit 2; }
      SEL+=("$1" "$2"); shift 2;;
    --set)
      [ $# -ge 2 ] || { echo "缺少 --set 的值"; exit 2; }
      SETS+=(--set "$2"); shift 2;;
    --methods) METHODS_FILTER=$2; shift 2;;
    --work)    WORK=$2; shift 2;;
    --tag)     TAG=$2; shift 2;;
    --lib)     LIB=$2; shift 2;;
    --force)   FORCE=1; shift;;
    --stop-on-error) STOP_ON_ERROR=1; shift;;
    --no-report) DO_REPORT=0; shift;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) sed -n '2,30p' "$0"; exit 0;;
    *) echo "未知参数: $1（--help 查看用法）"; exit 2;;
  esac
done

# ---- 校验 ----
[ -x "$PY" ] || { echo "编排 Python 不存在: $PY（可设 R2_PYTHON）"; exit 2; }
case "$LIB" in
  pytorch|tensorflow|oneflow|all) ;;
  *) echo "lib 必须是 pytorch|tensorflow|oneflow|all: $LIB"; exit 2;;
esac
if [ "$LIB" = all ]; then LIBS=(pytorch tensorflow oneflow); else LIBS=("$LIB"); fi

ALL_METHODS=(titanfuzz freefuzz mirrorfuzz dfuzz sf)   # SF 必须最后
METHODS=()
for m in "${ALL_METHODS[@]}"; do
  if [ -n "$METHODS_FILTER" ]; then
    case ",$METHODS_FILTER," in *,${m},*) METHODS+=("$m");; esac
  else
    METHODS+=("$m")
  fi
done
[ ${#METHODS[@]} -gt 0 ] || { echo "--methods 没有匹配到任何方法"; exit 2; }

mkdir -p "$WORK/logs"
MASTER_LOG="$WORK/logs/serial_${TAG}_master.log"
SUMMARY="$WORK/logs/serial_${TAG}_summary.txt"

# 单实例 master 锁（防止两个串型编排同时跑；各腿自身还有 flock）
if [ "$DRY_RUN" -eq 0 ]; then
  exec 9>"$WORK/.serial.lock"
  if ! flock -n 9; then
    echo "[serial] 已有串型编排在运行（$WORK/.serial.lock），拒绝重复启动"
    exit 42
  fi
fi

supported() {  # method lib
  case "$2:$1" in
    oneflow:titanfuzz|oneflow:freefuzz|oneflow:dfuzz) return 1;;
  esac
  return 0
}

status_of() {
  "$PY" - "$1" <<'EOF' 2>/dev/null || true
import json, sys
try:
    print((json.load(open(sys.argv[1], encoding="utf-8")).get("status") or ""))
except Exception:
    print("")
EOF
}

echo "==============================================================" | tee -a "$MASTER_LOG"
echo "[serial] $(date '+%F %T') libs=${LIBS[*]} tag=$TAG methods=${METHODS[*]} work=$WORK" | tee -a "$MASTER_LOG"
echo "[serial] 选择参数: ${SEL[*]:-全量}  覆盖参数: ${SETS[*]:-无}  force=$FORCE" | tee -a "$MASTER_LOG"

PLAN=()
for L in "${LIBS[@]}"; do
  for M in "${METHODS[@]}"; do
    if ! supported "$M" "$L"; then
      echo "[serial] skip $M/$L（方法不支持该库）" | tee -a "$MASTER_LOG"
      continue
    fi
    PLAN+=("$M:$L")
  done
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[serial] dry-run 计划（SF 最后）:"
  for item in "${PLAN[@]}"; do
    M=${item%%:*}; L=${item##*:}
    st=""
    res="$WORK/$TAG/$M/$L/result.json"
    [ -f "$res" ] && st=$(status_of "$res")
    echo "  - $M/$L  status=${st:-未运行}"
  done
  exit 0
fi

# ---- 逐条串型执行 ----
FAILS=()
OK=0
SKIPPED=0
T_ALL0=$(date +%s)
for item in "${PLAN[@]}"; do
  M=${item%%:*}; L=${item##*:}
  res="$WORK/$TAG/$M/$L/result.json"
  if [ "$FORCE" -ne 1 ] && [ -f "$res" ]; then
    st=$(status_of "$res")
    if [ "$st" = "completed" ]; then
      echo "[serial] $(date '+%F %T') skip $M/$L（已完成）" | tee -a "$MASTER_LOG"
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
  fi

  LOG="$WORK/logs/serial_${TAG}_${M}_${L}.log"
  T0=$(date +%s)
  echo "[serial] $(date '+%F %T') >>> START $M/$L  (log: $LOG)" | tee -a "$MASTER_LOG"
  (
    "$PY" "$R2/r2.py" run --method "$M" --lib "$L" \
        --tag "$TAG" --work "$WORK" \
        ${SEL[@]+"${SEL[@]}"} ${SETS[@]+"${SETS[@]}"}
  ) 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  T1=$(date +%s)
  dur=$((T1 - T0))
  st=$(status_of "$res")
  if [ "$rc" -eq 0 ]; then OK=$((OK + 1)); else FAILS+=("$M/$L(rc=$rc)"); fi
  echo "[serial] $(date '+%F %T') <<< END   $M/$L rc=$rc status=${st:-?} ${dur}s" | tee -a "$MASTER_LOG"
  if [ "$rc" -ne 0 ] && [ "$STOP_ON_ERROR" -eq 1 ]; then
    echo "[serial] --stop-on-error：终止后续方法" | tee -a "$MASTER_LOG"
    break
  fi
done

T_ALL1=$(date +%s)
TOTAL=$((T_ALL1 - T_ALL0))

{
  echo "串型编排完成 $(date '+%F %T')"
  echo "tag=$TAG libs=${LIBS[*]} methods=${METHODS[*]}"
  echo "成功腿=$OK 跳过腿=$SKIPPED 失败=${#FAILS[@]} 总耗时=${TOTAL}s"
  [ ${#FAILS[@]} -gt 0 ] && echo "失败: ${FAILS[*]}"
  echo "逐腿日志: $WORK/logs/serial_${TAG}_*_*.log"
} | tee "$SUMMARY" | tee -a "$MASTER_LOG"

if [ "$DO_REPORT" -eq 1 ]; then
  echo "[serial] $(date '+%F %T') 汇总报告..." | tee -a "$MASTER_LOG"
  "$PY" "$R2/r2.py" report --work "$WORK" 2>&1 | tee -a "$MASTER_LOG"
fi

if [ ${#FAILS[@]} -gt 0 ]; then
  exit 1
fi
exit 0
