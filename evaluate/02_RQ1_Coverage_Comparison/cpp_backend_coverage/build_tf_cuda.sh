#!/usr/bin/env bash
# build_tf_cuda.sh - instrument-compile TF 2.17 with CUDA + coverage, build wheel.
set -euo pipefail

TF_SRC="${1:-$PWD/tensorflow}"
VENV_PY="${2:?usage: build_tf_cuda.sh TF_SRC VENV_PY LLVM_DIR BAZEL}"
LLVM_DIR="${3:?}"
BAZEL="${4:?}"

CUDA_DIR=/home/zhourongkui/work/2025/SF/cov/toolchain/cuda-12.4
CLANG="$LLVM_DIR/bin/clang"
CLANGXX="$LLVM_DIR/bin/clang++"

export PATH="$LLVM_DIR/bin:$CUDA_DIR/bin:$(dirname "$BAZEL"):$PATH"
export CC="$CLANG"
export CXX="$CLANGXX"
export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export C_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export LIBRARY_PATH="/usr/lib/gcc/x86_64-linux-gnu/11:/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$LLVM_DIR/lib:$CUDA_DIR/lib64:${LD_LIBRARY_PATH:-}"

# --- configure (non-interactive, CUDA) ---
export PYTHON_BIN_PATH="$VENV_PY"
export PYTHON_LIB_PATH="$("$VENV_PY" -c 'import site; print(site.getsitepackages()[0])')"
export TF_NEED_CUDA=1
export TF_CUDA_VERSION=12.4
export TF_CUDA_COMPUTE_CAPABILITIES="7.5,8.6"
export TF_CUDA_PATHS="$CUDA_DIR"
export CUDA_TOOLKIT_PATH="$CUDA_DIR"
export TF_CUDNN_VERSION=9
export TF_NEED_TENSORRT=0
export TF_NCCL_VERSION=""
export TF_NEED_ROCM=0
export TF_NEED_CLANG=1
export TF_DOWNLOAD_CLANG=0
export TF_SET_ANDROID_WORKSPACE=0
export TF_ENABLE_XLA=0
export CC_OPT_FLAGS="-Wno-sign-compare"

cd "$TF_SRC"
echo "=== ./configure (CUDA) ==="
./configure

echo "=== bazel build pip package (coverage + CUDA) ==="
"$BAZEL" build \
  --jobs=16 \
  --distdir=/home/zhourongkui/work/2025/SF/cov/tf_distdir \
  --http_timeout_scaling=10 \
  --repo_env=TF_NEED_TENSORRT=0 \
  --repo_env=TF_NCCL_VERSION= \
  --repo_env=TF_NEED_CUDA=1 \
  --repo_env=TF_CUDNN_VERSION=9 \
  --repo_env=TF_CUDA_VERSION=12.4 \
  --repo_env=TF_CUDA_COMPUTE_CAPABILITIES=7.5,8.6 \
  --repo_env=TF_CUDA_PATHS=$CUDA_DIR \
  --repo_env=CUDA_TOOLKIT_PATH=$CUDA_DIR \
  --copt=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 \
  --host_copt=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 \
  --linkopt=-L/usr/lib/gcc/x86_64-linux-gnu/11 \
  --host_linkopt=-L/usr/lib/gcc/x86_64-linux-gnu/11 \
  --action_env=LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11:/usr/lib/x86_64-linux-gnu \
  --copt=-O0 --copt=-g \
  --copt=-Wno-error=unused-command-line-argument \
  --host_copt=-Wno-error=unused-command-line-argument \
  --copt=-fprofile-instr-generate --copt=-fcoverage-mapping \
  --linkopt=-fprofile-instr-generate \
  --linkopt=-fuse-ld=lld \
  --linkopt=-Wl,--strip-debug \
  //tensorflow/tools/pip_package:wheel

echo "=== build_pip_package done ==="
