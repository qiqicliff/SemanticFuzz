# Semantic-Unit Combination Evaluation — Report

Full combination space `C_full = V_d x V_c x V_p x V_f x V_e` over the five
semantic units (Definition, Syntactic Constraint, Parameters, Functionality,
Example), followed by syntax-error pruning (type compatibility, parameter
dependency, value-range) to obtain the valid space `U`.

## overall

- APIs with combination data: 6,395
- APIs with any pruned combination (binding/type-incompat/dependency): 1,138

### theoretical |C_full| (before type-binding)

| Metric | Value |
| --- | --- |
| #APIs | 6,395 |
| min | 0 |
| median | 3 |
| mean | 11.98 |
| max | 6,534 |
| p90 | 20.00 |
| p95 | 40.00 |
| p99 | 152.00 |

### |U| (valid combination count after binding + pruning)

| Metric | Value |
| --- | --- |
| #APIs | 6,395 |
| min | 0 |
| median | 2 |
| mean | 7.56 |
| max | 1,140 |
| p90 | 14.00 |
| p95 | 25.00 |
| p99 | 114.00 |

### |U| histogram

| Bucket | #APIs |
| --- | --- |
| 1 | 2,311 |
| 2-10 | 2,407 |
| 11-100 | 731 |
| 101-1e3 | 73 |
| 1e3-1e4 | 1 |
| 1e4-1e5 | 0 |
| 1e5-1e6 | 0 |
| >1e6 | 0 |

### validity ratio  |U| / |C_full|

| Metric | Value |
| --- | --- |
| #APIs | 6,395 |
| min | 0.00 |
| median | 1.00 |
| mean | 0.84 |
| max | 1.00 |
| p90 | 1.00 |
| p95 | 1.00 |
| p99 | 1.00 |

### Prune reasons

| Reason | #combinations removed |
| --- | --- |
| type_inconsistency | 6,848 |
| type_incompatibility | 78 |

## pytorch

- APIs with combination data: 1,992
- APIs with any pruned combination (binding/type-incompat/dependency): 356

### theoretical |C_full| (before type-binding)

| Metric | Value |
| --- | --- |
| #APIs | 1,992 |
| min | 0 |
| median | 2.00 |
| mean | 6.43 |
| max | 432 |
| p90 | 15.00 |
| p95 | 24.00 |
| p99 | 64.72 |

### |U| (valid combination count after binding + pruning)

| Metric | Value |
| --- | --- |
| #APIs | 1,992 |
| min | 0 |
| median | 1.00 |
| mean | 3.72 |
| max | 125 |
| p90 | 8.00 |
| p95 | 15.00 |
| p99 | 32.36 |

### |U| histogram

| Bucket | #APIs |
| --- | --- |
| 1 | 919 |
| 2-10 | 662 |
| 11-100 | 143 |
| 101-1e3 | 1 |
| 1e3-1e4 | 0 |
| 1e4-1e5 | 0 |
| 1e5-1e6 | 0 |
| >1e6 | 0 |

### validity ratio  |U| / |C_full|

| Metric | Value |
| --- | --- |
| #APIs | 1,992 |
| min | 0.00 |
| median | 1.00 |
| mean | 0.83 |
| max | 1.00 |
| p90 | 1.00 |
| p95 | 1.00 |
| p99 | 1.00 |

### Prune reasons

| Reason | #combinations removed |
| --- | --- |
| type_inconsistency | 525 |
| type_incompatibility | 12 |

## tensorflow

- APIs with combination data: 4,403
- APIs with any pruned combination (binding/type-incompat/dependency): 782

### theoretical |C_full| (before type-binding)

| Metric | Value |
| --- | --- |
| #APIs | 4,403 |
| min | 0 |
| median | 3 |
| mean | 14.50 |
| max | 6,534 |
| p90 | 24.00 |
| p95 | 48.00 |
| p99 | 190.00 |

### |U| (valid combination count after binding + pruning)

| Metric | Value |
| --- | --- |
| #APIs | 4,403 |
| min | 0 |
| median | 2 |
| mean | 9.30 |
| max | 1,140 |
| p90 | 18.00 |
| p95 | 34.70 |
| p99 | 152.00 |

### |U| histogram

| Bucket | #APIs |
| --- | --- |
| 1 | 1,392 |
| 2-10 | 1,745 |
| 11-100 | 588 |
| 101-1e3 | 72 |
| 1e3-1e4 | 1 |
| 1e4-1e5 | 0 |
| 1e5-1e6 | 0 |
| >1e6 | 0 |

### validity ratio  |U| / |C_full|

| Metric | Value |
| --- | --- |
| #APIs | 4,403 |
| min | 0.00 |
| median | 1.00 |
| mean | 0.84 |
| max | 1.00 |
| p90 | 1.00 |
| p95 | 1.00 |
| p99 | 1.00 |

### Prune reasons

| Reason | #combinations removed |
| --- | --- |
| type_inconsistency | 6,323 |
| type_incompatibility | 66 |

### pytorch — top-15 largest theoretical combination spaces

| API | |V_d| | |V_c| | |V_p| | |V_f| | |V_e| | |C_full| | |U| | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `torch.jit.script` | 1 | 1 | 9 | 8 | 6 | 432 | 48 | 0.11 |
| `torch.linalg.matrix_rank` | 1 | 1 | 8 | 8 | 5 | 320 | 40 | 0.12 |
| `torch.linalg.norm` | 1 | 1 | 6 | 8 | 6 | 288 | 48 | 0.17 |
| `torch.linalg.pinv` | 1 | 1 | 8 | 8 | 3 | 192 | 24 | 0.12 |
| `torch.gradient` | 1 | 1 | 3 | 8 | 6 | 144 | 48 | 0.33 |
| `torch.utils.data.default_convert` | 1 | 1 | 5 | 5 | 5 | 125 | 125 | 1.00 |
| `torch.nn.Upsample` | 1 | 1 | 2 | 7 | 7 | 98 | 49 | 0.50 |
| `torch.linalg.cond` | 1 | 1 | 4 | 8 | 3 | 96 | 24 | 0.25 |
| `torch.nn.Conv2d` | 1 | 1 | 3 | 8 | 4 | 96 | 32 | 0.33 |
| `torch.distributed.HashStore` | 1 | 1 | 1 | 8 | 11 | 88 | 0 | 0.00 |
| `torch.Generator` | 1 | 1 | 1 | 8 | 10 | 80 | 80 | 1.00 |
| `torch.linalg.matrix_norm` | 1 | 1 | 4 | 5 | 4 | 80 | 0 | 0.00 |
| `torch.distributed.Store` | 1 | 1 | 1 | 8 | 10 | 80 | 0 | 0.00 |
| `torch.sparse_coo_tensor` | 1 | 1 | 3 | 5 | 5 | 75 | 25 | 0.33 |
| `torch.nn.Conv3d` | 1 | 1 | 3 | 8 | 3 | 72 | 24 | 0.33 |

### tensorflow — top-15 largest theoretical combination spaces

| API | |V_d| | |V_c| | |V_p| | |V_f| | |V_e| | |C_full| | |U| | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tensorflow.raw_ops.BatchMatMulV3` | 1 | 1 | 1,089 | 6 | 1 | 6,534 | 0 | 0.00 |
| `tensorflow.raw_ops.SparseAdd` | 1 | 1 | 228 | 5 | 1 | 1,140 | 1,140 | 1.00 |
| `tensorflow.raw_ops.QuantizedDepthwiseConv2DWithBiasAndReluAndRequantize` | 1 | 1 | 500 | 2 | 1 | 1,000 | 0 | 0.00 |
| `tensorflow.raw_ops.UnsortedSegmentSum` | 1 | 1 | 114 | 8 | 1 | 912 | 912 | 1.00 |
| `tensorflow.raw_ops.TopKV2` | 1 | 1 | 108 | 6 | 1 | 648 | 0 | 0.00 |
| `tensorflow.add` | 1 | 1 | 16 | 5 | 6 | 480 | 480 | 1.00 |
| `tensorflow.math.add` | 1 | 1 | 16 | 5 | 6 | 480 | 480 | 1.00 |
| `tensorflow.raw_ops.ArgMax` | 1 | 1 | 216 | 2 | 1 | 432 | 0 | 0.00 |
| `tensorflow.cumsum` | 1 | 1 | 14 | 6 | 5 | 420 | 420 | 1.00 |
| `tensorflow.raw_ops.Bitcast` | 1 | 1 | 17 | 6 | 4 | 408 | 408 | 1.00 |
| `tensorflow.raw_ops.QuantizedMatMulWithBiasAndRequantize` | 1 | 1 | 100 | 4 | 1 | 400 | 0 | 0.00 |
| `tensorflow.raw_ops.SegmentMinV2` | 1 | 1 | 48 | 8 | 1 | 384 | 192 | 0.50 |
| `tensorflow.raw_ops.Cumprod` | 1 | 1 | 19 | 5 | 4 | 380 | 380 | 1.00 |
| `tensorflow.raw_ops.Cumsum` | 1 | 1 | 19 | 5 | 4 | 380 | 380 | 1.00 |
| `tensorflow.raw_ops.SegmentProdV2` | 1 | 1 | 76 | 5 | 1 | 380 | 380 | 1.00 |
