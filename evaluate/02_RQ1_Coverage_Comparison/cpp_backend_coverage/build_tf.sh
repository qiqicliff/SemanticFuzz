#!/usr/bin/env bash
# build_tf.sh - instrument-compile TensorFlow 2.17.0 for C++ source-based
# coverage, then build the pip wheel (so Python tests hit instrumented C++).
#
# Mirrors FlashFuzz's tf2.16-cov.Dockerfile (minus libFuzzer): coverage flags
# are applied to tensorflow.* files via --per_file_copt, and the clang profile
# runtime is linked in.
#
# Usage: bash build_tf.sh <TF_SRC> <VENV_PY> <LLVM_DIR> <BAZEL_BIN>
set -euo pipefail

TF_SRC="${1:-$PWD/tensorflow}"
VENV_PY="${2:?usage: build_tf.sh TF_SRC VENV_PY LLVM_DIR BAZEL}"
LLVM_DIR="${3:?}"
BAZEL="${4:?}"

CLANG="$LLVM_DIR/bin/clang"
CLANGXX="$LLVM_DIR/bin/clang++"

export PATH="$LLVM_DIR/bin:$(dirname "$BAZEL"):$PATH"
export CC="$CLANG"
export CXX="$CLANGXX"
# Same gcc-12-is-incomplete workaround as torch: pin clang to gcc-11 headers.
export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export C_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export LIBRARY_PATH="/usr/lib/gcc/x86_64-linux-gnu/11:/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$LLVM_DIR/lib:${LD_LIBRARY_PATH:-}"

# --- configure (non-interactive) ---
export PYTHON_BIN_PATH="$VENV_PY"
export PYTHON_LIB_PATH="$("$VENV_PY" -c 'import site; print(site.getsitepackages()[0])')"
export TF_NEED_CUDA=0          # titan tf tests are 100% CPU
export TF_NEED_ROCM=0
export TF_NEED_CLANG=1
export TF_DOWNLOAD_CLANG=0     # use the clang above, not a downloaded one
export TF_SET_ANDROID_WORKSPACE=0
export TF_ENABLE_XLA=0
export CC_OPT_FLAGS="-Wno-sign-compare"

cd "$TF_SRC"
echo "=== ./configure ==="
./configure

echo "=== bazel build pip package (with coverage) ==="
"$BAZEL" build \
  --jobs=24 \
  --distdir=/home/zhourongkui/work/2025/SF/cov/tf_distdir \
  --http_timeout_scaling=10 \
  --copt=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 \
  --host_copt=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 \
  --linkopt=-L/usr/lib/gcc/x86_64-linux-gnu/11 \
  --host_linkopt=-L/usr/lib/gcc/x86_64-linux-gnu/11 \
  --action_env=LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11:/usr/lib/x86_64-linux-gnu \
  --copt=-O0 --copt=-g \
  --copt=-fprofile-instr-generate --copt=-fcoverage-mapping \
  --linkopt=-fprofile-instr-generate \
  --linkopt=-fuse-ld=lld \
  //tensorflow/tools/pip_package:wheel

echo "=== build_pip_package done ==="
