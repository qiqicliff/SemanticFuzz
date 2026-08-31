# RUN.md — 逐轮覆盖率（5 次重复）

## 用途
SF 与 DFuzz 在 1,455/2,340 测试集上的 **5 次独立重复** C++ 覆盖率累计曲线（`dfuzz_*_coverage_log.csv`、`results.json`）。
DFuzz 程序均为 CPU-only。

## 运行命令
```bash
# DFuzz（stride 采样，样本数对应 SF：PT ~5,265 / TF ~999）
./run_dfuzz_coverage.sh

# 手动模式
source env_runtime.sh
python run_cov2.py --lib torch --python ../cov/torch_venv/bin/python \
  --test-dir ../../DLF/cov0717/Dfuzz/torch \
  --binary ../cov/pytorch/torch/lib/libtorch_cpu.so --binary ../cov/pytorch/torch/lib/libtorch_cuda.so \
  --require "aten/src/ATen/native" --out-dir results/dfuzz_pt --stride 5 --batch-size 500 --merge-jobs 32 --workers 12 --timeout 120
```

## 输出
`dfuzz_pytorch_coverage_log.csv` / `dfuzz_tensorflow_coverage_log.csv`（每轮覆盖率轨迹）、`results.json`。

## 复现对应
论文 RQ1 1.1–1.6 的 5 次数组（DFuzz PT [32567,33089,33845,34023,34321]；SF PT [38954,39675,40658,41641,42362]）。
