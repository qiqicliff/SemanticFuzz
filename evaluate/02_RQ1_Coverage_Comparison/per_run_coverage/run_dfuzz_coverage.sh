#!/usr/bin/env bash
# Dfuzz 测试程序 C++ 覆盖率（与 SF 方法一致，样本数对应 SF：PT ~5265 / TF ~999）
# Dfuzz 程序均为 CPU-only（无 .cuda() / tf.device('/GPU:0')），故不加 --gpu。
set -euo pipefail
cd /home/zhourongkui/work/2025/SF/cov

LLVM_BIN=/home/zhourongkui/work/2025/SF/cov/toolchain/clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04/bin
export PATH="$LLVM_BIN:$PATH"

TORCH_PY=/home/zhourongkui/work/2025/SF/cov/torch_venv/bin/python
TF_PY=/home/zhourongkui/work/2025/SF/cov/tf_venv/bin/python
TORCH_LIBS=(/home/zhourongkui/work/2025/SF/cov/pytorch/torch/lib/libtorch_cpu.so
            /home/zhourongkui/work/2025/SF/cov/pytorch/torch/lib/libtorch_cuda.so)
TF_LIBS=(/home/zhourongkui/work/2025/SF/cov/tf_venv/lib/python3.11/site-packages/tensorflow/libtensorflow_cc.so.2
         /home/zhourongkui/work/2025/SF/cov/tf_venv/lib/python3.11/site-packages/tensorflow/libtensorflow_framework.so.2
         /home/zhourongkui/work/2025/SF/cov/tf_venv/lib/python3.11/site-packages/tensorflow/python/_pywrap_tensorflow_internal.so)

TORCH_BIN_FLAGS=()
for b in "${TORCH_LIBS[@]}"; do TORCH_BIN_FLAGS+=(--binary "$b"); done
TF_BIN_FLAGS=()
for b in "${TF_LIBS[@]}"; do TF_BIN_FLAGS+=(--binary "$b"); done

# ---- 1) Dfuzz PyTorch（CPU，stride 5 -> 5354 样本）----
source runner/env_runtime.sh
python3 runner/run_cov2.py --lib torch --python "$TORCH_PY" \
  --test-dir /home/zhourongkui/work/2025/DLF/cov0717/Dfuzz/torch \
  "${TORCH_BIN_FLAGS[@]}" --require "aten/src/ATen/native" \
  --out-dir /home/zhourongkui/work/2025/SF/cov/results/dfuzz_pt \
  --stride 5 --batch-size 500 --merge-jobs 32 --workers 12 --timeout 120

# ---- 2) Dfuzz TensorFlow（CPU，stride 39 -> 997 样本）----
source runner/env_tf_cuda.sh
python3 runner/run_cov2.py --lib tensorflow --python "$TF_PY" \
  --test-dir /home/zhourongkui/work/2025/DLF/cov0717/Dfuzz/tf \
  "${TF_BIN_FLAGS[@]}" --require "tensorflow/core/kernels" \
  --out-dir /home/zhourongkui/work/2025/SF/cov/results/dfuzz_tf \
  --stride 39 --batch-size 200 --merge-jobs 16 --workers 6 --timeout 180
