#!/usr/bin/env bash
# 轻量监控：每 10 分钟把 5 条腿的进度追加到 watch.log（nohup 后台常驻）
W=/path/to/work/2026/SF/sf3/r2/work/ablfull
while true; do
  echo "---- $(date '+%F %T') ----" >> "$W/watch.log"
  for leg in sf-direct/pytorch sf-no_boundary/pytorch sf-direct/tensorflow \
             sf-no_boundary/tensorflow sf/oneflow; do
    d="$W/$leg"
    ph=$(python3 -c "
import json
try:
  p=json.load(open('$d/progress.json'))
  print(p.get('phase'))
except Exception: print('n/a')
")
    res=$([ -f "$d/result.json" ] && echo RESULT || echo running)
    # mutate 进度：已执行目录/总目录
    mtot=0; mdon=0
    for r in "$d"/mutated_codes_*; do
      [ -d "$r" ] || continue
      n=$(find "$r" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l)
      m=$(find "$r" -maxdepth 1 -mindepth 1 -type d -exec test -f {}/fused_results.jsonl \; -print 2>/dev/null | wc -l)
      mtot=$((mtot+n)); mdon=$((mdon+m))
    done
    echo "  $leg: phase=$ph mutate=$mdon/$mtot $res" >> "$W/watch.log"
  done
  sleep 600
done
