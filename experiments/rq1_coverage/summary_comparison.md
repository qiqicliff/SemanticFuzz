# 方法对比实验汇总

生成时间: 2026-10-26 12:42:02

| 方法 | 库 | tag | 状态 | 程序数 | 计划API | 有测试API | API严 | API宽 | 覆盖行 | 总行 | 覆盖率 | token(调用/总量) | 生成耗时 | 覆盖耗时 | 总耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SF | pytorch | selftest | completed | 6 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | 5 次 / 4897 | 14s | 0s | 1.2m |
| SF | pytorch | selftest6 | completed | 283 | 6 | 6 | 5 | 6 | 34606 | 274742 | 12.60% | 35 次 / 43782 | 1.5m | 0s | 2.5m |
| SF | pytorch | selftest_tqdm | completed | 6 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | 5 次 / 4944 | 14s | 0s | 1.3m |
| TitanFuzz | pytorch | selftest | completed | 21 | 1 | 1 | 1 | 1 | 23301 | 274742 | 8.48% | N/A | 1.8m | 1.1m | 2.9m |
| TitanFuzz | pytorch | selftest_fp16 | completed | 104 | 1 | 1 | 1 | 1 | 23302 | 274742 | 8.48% | N/A | 1.3m | 1.1m | 2.4m |
| TitanFuzz | pytorch | selftest_opt | completed | 150 | 3 | 3 | 3 | 3 | 23460 | 274742 | 8.54% | N/A | 3.5m | 1.4m | 4.9m |
| TitanFuzz | pytorch | selftest_seed | completed | 107 | 2 | 2 | 2 | 2 | 23452 | 274742 | 8.54% | N/A | 1.4m | 1.2m | 2.5m |
| TitanFuzz | pytorch | selftest_tqdm | completed | 21 | 1 | 1 | 1 | 1 | 23301 | 274742 | 8.48% | N/A | 1.8m | 2.1m | 3.9m |
| FreeFuzz | pytorch | selftest | completed | 5 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | N/A | 4s | 1.1m | 1.2m |
| FreeFuzz | pytorch | selftest_opt | completed | 6 | 2 | 2 | 2 | 2 | 23298 | 274742 | 8.48% | N/A | 6s | 1.1m | 1.2m |
| FreeFuzz | pytorch | selftest_seed | completed | 9 | 4 | 3 | 3 | 3 | 23298 | 274742 | 8.48% | N/A | 6s | 1.1m | 1.2m |
| FreeFuzz | pytorch | selftest_tqdm | completed | 5 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | N/A | 4s | 1.1m | 1.2m |
| DFuzz | pytorch | selftest | completed | 35 | 1 | 1 | 1 | 1 | 23530 | 274742 | 8.56% | 36 次 / 21281 | 3.5m | 1.2m | 4.7m |
| DFuzz | pytorch | selftest_opt | completed | 70 | 2 | 2 | 2 | 2 | 23531 | 274742 | 8.56% | 72 次 / 41351 | 41s | 1.2m | 1.9m |
| DFuzz | pytorch | selftest_tqdm | completed | 35 | 1 | 1 | 1 | 1 | 23538 | 274742 | 8.57% | 36 次 / 20223 | 2.0m | 1.2m | 3.3m |
| MirrorFuzz | pytorch | selftest | completed | 4 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | 4 次 / 1202 | 24s | 1.0m | 1.4m |
| MirrorFuzz | pytorch | selftest_opt | completed | 14 | 4 | 4 | 4 | 4 | 23456 | 274742 | 8.54% | 14 次 / 4317 | 23s | 1.1m | 1.5m |
| MirrorFuzz | pytorch | selftest_tqdm | completed | 4 | 1 | 1 | 1 | 1 | 23298 | 274742 | 8.48% | 4 次 / 1203 | 23s | 1.0m | 1.4m |

## 说明

- **API 严**：至少 1 个运行成功程序的 API 数；**API 宽**：至少 1 个可执行（success/exception）程序的 API 数。
- **覆盖率**：coverage.py 对目标库包的行覆盖；SF 在变异执行时内联采集（框架 import 也在 coverage 内），基线统一在 CPU 回放。
- **token**：统一 Qwen3-80b 后端的调用次数 / prompt+completion 总量；TitanFuzz 使用本地 incoder-1B（原始配置）与 FreeFuzz（无 LLM）记为 N/A。
- **状态 \***：partial 表示该腿有 API 失败或未全部完成，重跑同一命令会自动续跑。
- FreeFuzz 只覆盖其挖矿库收录的 API（方法固有限制）；MirrorFuzz 仓库未附带 crash pool，按原实现回退 random generation。

## coverage 时间序列表

- 总表（time / tested_samples / coverage）：`coverage_series.csv`
- 每腿下采样表：`coverage_series.md`
- 共 12 条腿、70 个时间点。
- 对比图（coverage vs tested samples）：`coverage_vs_samples.svg`
