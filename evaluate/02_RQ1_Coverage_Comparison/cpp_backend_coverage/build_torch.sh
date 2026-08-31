#!/usr/bin/env bash
# build_torch.sh - instrument-compile PyTorch 2.4.0 for C++ source-based coverage.
#
# Flags mirror FlashFuzz's torch-*-cov.Dockerfile, minus the libFuzzer bits
# (we only need coverage, not fuzzing):
#   * USE_CPP_CODE_COVERAGE=1  -> adds -fprofile-instr-generate -fcoverage-mapping
#   * clang host compiler
#   * CUDA 12.4 toolkit (torch 2.4 rejects the system nvcc 11.7)
#
# Usage:
#   bash build_torch.sh <TORCH_SRC> <VENV_PYTHON> <CUDA_HOME> <BUILD_DIR>
set -euo pipefail

TORCH_SRC="${1:-$PWD/pytorch}"
VENV_PY="${2:?usage: build_torch.sh SRC PYTHON CUDA_HOME BUILD_DIR}"
CUDA_HOME="${3:?usage: build_torch.sh SRC PYTHON CUDA_HOME BUILD_DIR}"
BUILD_DIR="${4:-$TORCH_SRC/build_cov}"

LLVM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../toolchain" && pwd)/clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04"
CLANG="$LLVM_DIR/bin/clang"
CLANGXX="$LLVM_DIR/bin/clang++"
NVCC="$CUDA_HOME/bin/nvcc"

if [[ ! -x "$CLANG" || ! -x "$NVCC" ]]; then
  echo "Missing clang ($CLANG) or nvcc ($NVCC)" >&2
  exit 1
fi

export CC="$CLANG"
export CXX="$CLANGXX"
# The host has a broken/incomplete gcc-12 install (runtime dir exists, headers
# missing). Pin clang to gcc-11's headers + libstdc++ via env vars, which are
# respected by EVERY clang invocation (including torch's manual abi-check).
export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export C_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11"
export LIBRARY_PATH="/usr/lib/gcc/x86_64-linux-gnu/11:/usr/lib/x86_64-linux-gnu"
# libomp.so (LLVM OpenMP) lives in the LLVM lib dir; make it findable at
# configure-test + runtime. CUDA libs needed at runtime too.
export LD_LIBRARY_PATH="$LLVM_DIR/lib:$CUDA_HOME/lib64:$CUDA_HOME/nvvm/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export CMAKE_CUDA_COMPILER="$NVCC"
# Only the Turing SM 7.5 arch (RTX 2080 Ti) -> much faster than all-arches.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}"
# Cap parallelism: torch's biggest TUs (native kernels) can exceed 2GB each under
# clang; 48-way -j would risk OOM on a 125GB box already 41GB in use.
export MAX_JOBS="${MAX_JOBS:-24}"

export USE_CPP_CODE_COVERAGE=1
export CMAKE_BUILD_TYPE=Debug
export DEBUG=1
export BUILD_TEST=0
export USE_CUDA=1
export USE_CUDNN=0
export USE_MAGMA=0
export USE_NCCL=0
export USE_MKLDNN=0
export USE_OPENMP=0
export USE_DISTRIBUTED=0
export USE_KINETO=0
export USE_ONNX=0
export CMAKE_CXX_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 -O0 -g -fno-omit-frame-pointer -D_GLIBCXX_USE_CXX11_ABI=1 -Wno-error -fprofile-instr-generate -fcoverage-mapping"
export CMAKE_C_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 -O0 -g -fno-omit-frame-pointer -Wno-error -fprofile-instr-generate -fcoverage-mapping"
# torch's USE_CPP_CODE_COVERAGE only appends COMPILE flags; link the clang profile
# runtime ourselves (torch CMakeLists.txt:543 forwards $LDFLAGS to linker flags).
# --gcc-install-dir pins clang to gcc-11 headers (gcc-12 here is incomplete).
export LDFLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 -fprofile-instr-generate -fuse-ld=lld -fopenmp"

cd "$TORCH_SRC"
"$VENV_PY" -m pip install -r requirements.txt

echo "=== Building instrumented PyTorch (clang + coverage + CUDA $CUDA_HOME) ==="
"$VENV_PY" setup.py develop

echo "=== Build done. Instrumented libs: ==="
find "$TORCH_SRC" -name "libtorch_cpu.so" -o -name "libtorch_cuda.so" 2>/dev/null | head
