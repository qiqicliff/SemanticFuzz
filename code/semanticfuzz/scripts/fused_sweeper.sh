#!/bin/bash
# 融合后清理 sweeper：SF 变体目录一旦完成融合执行（__fused__.py 存在且
# 30 分钟无改动），其个体变体 .py 已全部嵌入融合文件，可安全删除。
# 保留：__fused__.py（含全部代码，可续跑）、*_meta.jsonl（元数据）。
# 只处理 SF 两个在跑腿；FreeFuzz 等已在早前按同模式清理过。
ROOTS=(
  /path/to/work/2026/SF/r2/work/full/sf/tensorflow/mutated_codes_tensorflow
  /path/to/work/2026/SF/r2/work/full/sf/pytorch/mutated_codes_pytorch
)
while true; do
  freed=0
  for root in "${ROOTS[@]}"; do
    [ -d "$root" ] || continue
    find "$root" -name '__fused__.py' -mmin +30 2>/dev/null | while read -r f; do
      d=$(dirname "$f")
      find "$d" -maxdepth 1 -name '*.py' ! -name '__fused__.py' ! -name '0_seed.py' -delete 2>/dev/null
    done
  done
  sleep 300
done
