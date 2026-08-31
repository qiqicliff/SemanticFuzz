#!/usr/bin/env bash
# Full coverage run (subsampled to fit ~8h) over the large CUDA datasets, with
# intermediate coverage records every batch. Three phases run sequentially:
#   1) PyTorch CPU  (DEVICE="cpu")
#   2) PyTorch CUDA (DEVICE="cuda")
#   3) TensorFlow   (each file runs /CPU:0 and /GPU:0)
#
# Sampling: --stride K takes every K-th test (across ALL api subdirs, so it is
# representative, not biased to the first APIs). Sample counts below:
#   PT  52649 files / stride 20  = ~2632 tests per phase
#   TF  95902 files / stride 160 = ~599  tests
#
# Each phase: runs tests in parallel subprocesses (CPU+GPU memory released per
# test), merges every batch into a cumulative profdata, records the current
# kernel line-coverage % to <out>/coverage_log.csv, deletes raw .profraw to
# bound disk. --merge-jobs tunes merge speed (torch profraw is small -> 32;
# TF profraw is 688MB -> 16 to avoid OOM).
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

# ---- 1) PyTorch, CPU (DEVICE="cpu") ----
source runner/env_runtime.sh
python3 runner/run_cov2.py --lib torch --python "$TORCH_PY" \
  --test-dir /home/zhourongkui/work/2025/SF/cov/seed/PT \
  "${TORCH_BIN_FLAGS[@]}" --require "aten/src/ATen/native" \
  --out-dir /home/zhourongkui/work/2025/SF/cov/results/pt_full_cpu \
  --stride 10 --batch-size 500 --merge-jobs 32 --workers 12 --timeout 120

# ---- 2) PyTorch, CUDA (DEVICE="cuda") ----
python3 runner/run_cov2.py --lib torch --python "$TORCH_PY" \
  --test-dir /home/zhourongkui/work/2025/SF/cov/seed/PT_cuda \
  "${TORCH_BIN_FLAGS[@]}" --require "aten/src/ATen/native" \
  --out-dir /home/zhourongkui/work/2025/SF/cov/results/pt_full_cuda \
  --stride 10 --batch-size 500 --merge-jobs 32 --workers 8 --timeout 120 --gpu

# ---- 3) TensorFlow, CPU + GPU (each file runs /CPU:0 and /GPU:0) ----
source runner/env_tf_cuda.sh
python3 runner/run_cov2.py --lib tensorflow --python "$TF_PY" \
  --test-dir "/home/zhourongkui/work/2025/SF/cov/seed/TF/SF/home/zhourongkui/work/2025/DLF/fuzz/all_prog/tf" \
  "${TF_BIN_FLAGS[@]}" --require "tensorflow/core/kernels" \
  --out-dir /home/zhourongkui/work/2025/SF/cov/results/tf_full \
  --stride 96 --batch-size 200 --merge-jobs 16 --workers 6 --timeout 180 --gpu
