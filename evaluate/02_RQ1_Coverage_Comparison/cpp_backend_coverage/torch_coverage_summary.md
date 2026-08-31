# PyTorch 2.4.0 C++ Backend Coverage (llvm-cov)

Instrumentation: clang 17 `-fprofile-instr-generate -fcoverage-mapping` via
`USE_CPP_CODE_COVERAGE=1` + CUDA 12.4 (SM 7.5). Build: Debug `-O0 -g`.

Test set: `DLF/titan_dlf/titan/torch/torch/valid/*.py` — 694 snippets (all CPU).
Result: **667 passed, 27 failed** (96.1% runnable), 0 timeouts.

## Coverage (line coverage, `aten/src/ATen/native` only)

| Metric | Value |
|---|---|
| Files matched | 480 |
| Lines covered | 6985 |
| Lines total | 121742 |
| **Native kernel line coverage** | **5.74%** |
| Overall (all of libtorch_cpu+cuda) | 6.25% (68202/1090366) |

Top covered kernels: `Reduce.h` 82%, `SumKernel.cpp` 65%, `Loops.h` 68%,
`ConvolutionMM2d.cpp` 48%, `UnaryOpsKernel.cpp` 24%, `LinearAlgebra.cpp` 21%.

Artifacts: `results/torch_full_report/{summary.json, per_file.csv, merged.profdata}`.
