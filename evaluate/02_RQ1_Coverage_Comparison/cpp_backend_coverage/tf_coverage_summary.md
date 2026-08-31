# TensorFlow 2.17.0 C++ Backend Coverage (llvm-cov)

Instrumentation: clang 17 `-fprofile-instr-generate -fcoverage-mapping` via GLOBAL
`--copt` (the `--per_file_copt=+tensorflow.*@...` pattern does NOT instrument the
real compute kernels — `tf_kernel_library` macro targets bypass it; the kernels
live in `libtensorflow_cc.so.2`). Build: bazel 6.5.0, `//tensorflow/tools/pip_package:wheel`.

Test set: `DLF/titan_dlf/titan/tf/tf/valid/*.py` — 445 snippets (all CPU).
Result: **445 passed, 0 failed**.

## Coverage (line coverage, `tensorflow/core/kernels` only)

| Metric | Value |
|---|---|
| Files matched | 701 |
| Lines covered | 2012 |
| Lines total | 114823 |
| **Kernel line coverage** | **1.75%** |
| Overall (all of libtensorflow_cc+framework+pywrap) | 0.75% (27792/3687859) |

Top covered kernels: `gather_functor.h` 92%, `topk_op.cc` 76%,
`reshape_op.h` 72%, `gather_op.cc` 61%, `sequence_ops.cc` 64%,
`cast_op.cc` 53%, `transpose_op.cc` 60%, `reduction_ops_common.h` 57%.

Artifacts: `results/tf_full_report/{summary.json, per_file.csv, merged.profdata}`.
