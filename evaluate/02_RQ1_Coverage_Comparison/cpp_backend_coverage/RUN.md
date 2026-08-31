# RUN.md — C++ 后端（内核级）行覆盖率

## 用途
测量 SF / DFuzz / TitanFuzz 等测试程序对 DL 框架 **C++ 内核**（`aten/src/ATen/native`、
`tensorflow/core/kernels`）的行覆盖率（clang `-fprofile-instr-generate`，非 Python line coverage）。

数据：`pytorch_summary.json`（Codebase 121,733 / 测试集 1,455）、`tensorflow_summary.json`（136,902 / 2,340）、
`*_per_file.csv`、`*_coverage_summary.md`。

## 依赖（需 instrumented 框架构建，见同目录 build 脚本）
- 工具链：`cov/toolchain/`（clang+llvm-17.0.6、bazel-6.5.0、CUDA 12.4）→ `build_torch.sh` / `build_tf.sh` / `build_tf_cuda.sh`
- 运行环境：`env_runtime.sh`（torch）、`env_tf.sh`
- 测试程序目录：SF（`cov/seed/PT`、`cov/seed/TF`）、DFuzz（`DLF/cov0717/Dfuzz/{torch,tf}`）

## 运行命令
```bash
# 冒烟（先建构建）：
./build_torch.sh                  # 构建注入覆盖率探针的 PyTorch
./build_tf.sh                   # 构建注入覆盖率探针的 TensorFlow
source env_runtime.sh

# 采集（PT 1,455 / TF 2,340 测试集，全量在 ~8h/12.5h 预算内）
python run_cov.py --lib torch       --python ../cov/torch_venv/bin/python \
                 --test-dir ../cov/seed/PT --out-dir results/torch_full \
                 --binary ../cov/pytorch/torch/lib/libtorch_cpu.so \
                 --binary ../cov/pytorch/torch/lib/libtorch_cuda.so \
                 --require "aten/src/ATen/native" --workers 24 --timeout 60
python run_cov.py --lib tensorflow --python ../cov/tf_venv/bin/python \
                 --test-dir ../cov/seed/TF --out-dir results/tf_full \
                 --binary .../tensorflow/libtensorflow_cc.so.2 --require "tensorflow/core/kernels"

# 报告
python gen_report.py --profraw-dir results/torch_full --binary .../libtorch_cpu.so \
                  --require "aten/src/ATen/native" --out-dir report/
source env_tf.sh
python gen_report.py --profraw-dir results/tf_full --binary .../libtensorflow_cc.so.2 \
                  --require "tensorflow/core/kernels" --out-dir report/
# 或全自动流程：
./run_full_coverage.sh
```

## 输出
`pytorch_summary.json` / `tensorflow_summary.json`（Codebase 行数、已覆盖行、覆盖率 %）、逐文件 CSV。

## 复现对应
论文 RQ1 Table tab-c++-backend-cov（SF 40,658±622 / 26,970±1,163；DFuzz 33,569±323 / 20,447±357）。
