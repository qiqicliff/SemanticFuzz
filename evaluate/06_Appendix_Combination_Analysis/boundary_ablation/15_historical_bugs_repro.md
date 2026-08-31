# 边界变异 / 边界来源消融 —— 15 个代表性 Bug 复现明细

> 用途：复现 RQ3.7 边界变异与边界来源消融（boundary-source ablation）所用的 **15 个代表 Bug**。
> 数据源：`bug_traceability/per_bug_traceability.csv`（75 个漏洞账目，逐条含 Issue 链接/影响版本/触发描述/最小复现代码）+ `boundary_ablation/ablation_boundary_source.json`（边界类型与三来源覆盖）。
> 四库 15 bug = PT 10 + TF 5；边界来源覆盖（document / historical / LLM）= 0/15、13/15、15/15。
> **影响版本**：PT = **PyTorch 2.6.0**、TF = **TensorFlow 2.17.0**；复现环境 Ubuntu 22.04、Python 3.10、CPU 或单卡 A800，单测时限 600 s。

---

## 汇总表

| # | Issue | API | 影响版本 | 边界类型 | 边界取值 | 覆盖(文/史/LLM) | 状态 |
|---|---|---|---|---|---|---|---|
| 1 | pytorch/pytorch#169255 | `torch.nn.quantized.Conv2d` | PyTorch 2.6.0 | zero | stride=0 (quantized Conv2d) | N/Y/Y | fixed |
| 2 | pytorch/pytorch#161877 | `torch.nn.Conv1d` | PyTorch 2.6.0 | huge | padding=INT64_MAX (Conv1d) | N/Y/Y | fixed |
| 3 | pytorch/pytorch#161874 | `torch.nn.quantized.Conv2d` | PyTorch 2.6.0 | huge | stride=2^55 (quantized Conv2d + hook) | N/Y/Y | confirmed (pending fix) |
| 4 | pytorch/pytorch#169741 | `torch.nn.ReplicationPad2d` | PyTorch 2.6.0 | huge | padding=INT64_MAX (ReplicationPad2d) | N/Y/Y | fixed |
| 5 | pytorch/pytorch#150388 | `torch.as_strided_scatter` | PyTorch 2.6.0 | huge/overflow | storage_offset=INT64_MAX (as_strided_scatter) | N/Y/Y | confirmed (pending fix) |
| 6 | tensorflow/tensorflow#105302 | `tf.raw_ops.TensorListSetItem` | TensorFlow 2.17.0 | huge | index=INT64_MAX (TensorListSetItem) | N/Y/Y | fixed |
| 7 | tensorflow/tensorflow#104876 | `tf.raw_ops.GatherV2` | TensorFlow 2.17.0 | out-of-range | axis=9 out of [-rank,rank) (GatherV2) | N/Y/Y | fixed |
| 8 | pytorch/pytorch#163450 | `torch.linalg.ldl_solve` | PyTorch 2.6.0 | out-of-range | pivot [7,11] > n=5 (ldl_solve) | N/Y/Y | confirmed (pending fix) |
| 9 | pytorch/pytorch#166405 | `torch.nn.functional.batch_norm` | PyTorch 2.6.0 | negative | eps=-1.0 (batch_norm) | N/Y/Y | fixed |
| 10 | tensorflow/tensorflow#102492 | `tf.raw_ops.NearestNeighbors` | TensorFlow 2.17.0 | negative | k=-1 (NearestNeighbors) | N/Y/Y | confirmed (pending fix) |
| 11 | tensorflow/tensorflow#104796 | `tf.raw_ops.ResourceApplyAdagradV2` | TensorFlow 2.17.0 | dtype | var float32 vs hyper float64 (AdagradV2) | N/Y/Y | confirmed (pending fix) |
| 12 | pytorch/pytorch#161769 | `torch.linalg.matrix_rank` | PyTorch 2.6.0 | dtype/tolerance | complex64 + float16 atol/rtol (matrix_rank) | N/Y/Y | confirmed (pending fix) |
| 13 | pytorch/pytorch#175978 | `torch.nn.lstm_cell` | PyTorch 2.6.0 | cross-shape | input batch 6 vs hidden batch 3 (lstm_cell) | N/Y/Y | fixed |
| 14 | tensorflow/tensorflow#97672 | `tf.image.combined_non_max_suppression` | TensorFlow 2.17.0 | rank | scores [2] vs required [2,3,2] (NMS) | N/Y/Y | confirmed (pending fix) |
| 15 | pytorch/pytorch#166409 | `torch.polygamma` | PyTorch 2.6.0 | high-order | order n=200 (polygamma) | N/Y/Y | fixed |

---

## Bug #1：pytorch/pytorch#169255

- **API**：`torch.nn.quantized.Conv2d`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/169255
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Segfault / division-by-zero（Division By Zero）
- **开发者状态**：fixed
- **边界类型 / 取值**：zero / `stride=0 (quantized Conv2d)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Creating a torch.nn.quantized.Conv2d layer with stride=0 on CPU/GPU with PyTorch 2.6.0 on Ubuntu 22.04.5 LTS. The crash occurs during initialization due to division by zero in internal output shape computation.

**最小复现代码（Minimal reproducer）：**

```python
import torch
import torch.nn.quantized as nnq

conv_layer = nnq.Conv2d(3, 16, kernel_size=3, stride=0, padding=1, bias=True)  # Triggers floating point exception
```

---

## Bug #2：pytorch/pytorch#161877

- **API**：`torch.nn.Conv1d`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/161877
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Incorrect result / ordinary crash（Aborted）
- **开发者状态**：fixed
- **边界类型 / 取值**：huge / `padding=INT64_MAX (Conv1d)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Using padding value of 9223372036854775803 (max int64) with Conv1d on CPU, causing integer overflow during 2*pad_width calculation, leading to realloc() invalid pointer and abort. Reproducible on Linux with glibc-2.39, Intel Xeon CPU, PyTorch 2.6.0+cu124.

**最小复现代码（Minimal reproducer）：**

```python
import torch
from torch.nn import Conv1d

input_data = torch.randn(1, 16, 100)
conv = Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=9223372036854775803)
output = conv(input_data)
```

---

## Bug #3：pytorch/pytorch#161874

- **API**：`torch.nn.quantized.Conv2d`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/161874
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Incorrect result / ordinary crash（Crash）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：huge / `stride=2^55 (quantized Conv2d + hook)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Using stride=36028797018963967 (an extremely large value) in torch.nn.quantized.Conv2d with register_full_backward_hook called. Triggered on CPU/GPU (NVIDIA RTX A6000, AMD EPYC) with Linux Ubuntu 22.04, PyTorch 2.5.1 built with CUDA 12.4. The bug is triggered by invalid stride value causing integer overflow or division by zero in backward hook registration.

**最小复现代码（Minimal reproducer）：**

```python
import torch
import torch.nn.quantized as nnq
input_data = torch.randn(1, 3, 32, 32)
conv_layer = nnq.Conv2d(3, 16, kernel_size=3, stride=36028797018963967, padding=1, bias=True)

def backward_hook(module, grad_input, grad_output):
    print('Backward hook called')
    return grad_input

handle = conv_layer.register_full_backward_hook(backward_hook, prepend=False)
```

---

## Bug #4：pytorch/pytorch#169741

- **API**：`torch.nn.ReplicationPad2d`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/169741
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Memory-related defect（Heap Buffer Overflow）
- **开发者状态**：fixed
- **边界类型 / 取值**：huge / `padding=INT64_MAX (ReplicationPad2d)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Using extremely large padding values near INT64_MAX (e.g., 9223372036854775807) with ReplicationPad2d or torch.nn.functional.pad with mode='replicate' on CPU or GPU, causing integer overflow in output size calculation leading to invalid memory access.

**最小复现代码（Minimal reproducer）：**

```python
import torch
torch.nn.functional.pad(torch.randn(1, 1, 4), (2**63 - 1, 0), mode="replicate")
```

---

## Bug #5：pytorch/pytorch#150388

- **API**：`torch.as_strided_scatter`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/150388
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Memory-related defect（Memory Corruption）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：huge/overflow / `storage_offset=INT64_MAX (as_strided_scatter)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Input tensor of shape (4, 4), src tensor of shape (2, 2), size=(2, 2), stride=(2, 1), and storage_offset=9223372036854775807 (maximum int64 value) on CPU with glibc-2.35. The bug triggers due to integer overflow in storage size calculation leading to double free or corruption.

**最小复现代码（Minimal reproducer）：**

```python
import torch
input = torch.randn(4, 4)
src = torch.full((2, 2), 10.0)
size = (2, 2)
stride = (2, 1)
storage_offset = 9223372036854775807
torch.as_strided_scatter(input, src, size, stride, storage_offset)
# Expected: RuntimeError about storage size overflow
# Actual in <=2.6.0: double free or corruption (out) + segfault
```

---

## Bug #6：tensorflow/tensorflow#105302

- **API**：`tf.raw_ops.TensorListSetItem`
- **Issue 链接**：https://github.com/tensorflow/tensorflow/issues/105302
- **影响版本**：TensorFlow 2.17.0
- **缺陷类别**：Segfault / division-by-zero（Segfault）
- **开发者状态**：fixed
- **边界类型 / 取值**：huge / `index=INT64_MAX (TensorListSetItem)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Calling tf.raw_ops.TensorListSetItem with index=9223372036854775807 (INT64_MAX), resize_if_index_out_of_bounds=True, element_dtype=tf.float32, element_shape=[2], and input tensor list created with EmptyTensorList. Triggered on CPU/GPU with any system memory configuration due to excessive memory allocation attempt.

**最小复现代码（Minimal reproducer）：**

```python
import tensorflow as tf
input_handle = tf.raw_ops.EmptyTensorList(element_dtype=tf.float32, element_shape=tf.TensorShape([2]), max_num_elements=5)
index = tf.constant(9223372036854775807, dtype=tf.int32)
item = tf.constant([1.0, 2.0], dtype=tf.float32)
output_handle = tf.raw_ops.TensorListSetItem(input_handle=input_handle, index=index, item=item, resize_if_index_out_of_bounds=True, name='SetItem')
```

---

## Bug #7：tensorflow/tensorflow#104876

- **API**：`tf.raw_ops.GatherV2`
- **Issue 链接**：https://github.com/tensorflow/tensorflow/issues/104876
- **影响版本**：TensorFlow 2.17.0
- **缺陷类别**：Runtime error（INTERNAL ASSERT FAILURE）
- **开发者状态**：fixed
- **边界类型 / 取值**：out-of-range / `axis=9 out of [-rank,rank) (GatherV2)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> Calling tf.raw_ops.GatherV2 with a 2D tensor and an invalid axis parameter (axis=9), on a GPU-enabled system with CUDA. The crash occurs during CUDA device context initialization due to out-of-memory error, even though the axis value is out of bounds and should trigger an InvalidArgumentError.

**最小复现代码（Minimal reproducer）：**

```python
import tensorflow as tf
resource = tf.Variable([[1, 2, 3], [4, 5, 6]], dtype=tf.int32)
indices = tf.constant([0, 1], dtype=tf.int32)
dtype = tf.int32
batch_dims = 0
output = tf.raw_ops.GatherV2(params=resource, indices=indices, axis=9, batch_dims=batch_dims)
```

---

## Bug #8：pytorch/pytorch#163450

- **API**：`torch.linalg.ldl_solve`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/163450
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Memory-related defect（Heap Buffer Overflow）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：out-of-range / `pivot [7,11] > n=5 (ldl_solve)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> Input pivot vector contains values (7, 11) exceeding the number of columns (5) in the input matrix A; input matrix A is 5x5, but pivots are [2, 3, 5, 7, 11]; CPU execution; hermitian=False; PyTorch 2.6.0+cu124 on Ubuntu 24.04 with glibc-2.39.

**最小复现代码（Minimal reproducer）：**

```python
import torch
DEVICE = "cpu"
device = DEVICE
torch.manual_seed(42)
torch.cuda.manual_seed(42)

A = torch.tensor([[16.0, 4.0, 0.0, 0.0, 0.0], [4.0, 10.0, 8.0, 0.0, 0.0], [0.0, 8.0, 29.0, 1.0, 0.0], [0.0, 0.0, 1.0, 17.0, 9.0], [0.0, 0.0, 0.0, 9.0, 7.0]], device=device)
LD = torch.linalg.cholesky(A).to(device)
pivots = torch.tensor([2, 3, 5, 7, 11], device=device)
B = torch.tensor([[1, 2.0, 3.0], [4.0, 5.0, 1], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0], [12.0, 13.0, 14.0]], device=device)
result = torch.linalg.ldl_solve(LD, pivots, B, hermitian=False, out=None)

# Expected: Valid output or error
# Actual: malloc(): unsorted double linked list corrupted; Aborted or Segmentation fault
```

---

## Bug #9：pytorch/pytorch#166405

- **API**：`torch.nn.functional.batch_norm`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/166405
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Incorrect result / ordinary crash（Inconsistent Results）
- **开发者状态**：fixed
- **边界类型 / 取值**：negative / `eps=-1.0 (batch_norm)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Input tensor with shape [1,1,1,1], running_mean of zeros, running_var of ones, and eps=-1.0 (negative epsilon). Bug triggers on both CPU and CUDA, but produces NaN on CPU and inf on CUDA. Hardware: AMD EPYC CPU and NVIDIA RTX A6000 GPU.

**最小复现代码（Minimal reproducer）：**

```python
import torch
import torch.nn.functional as F
torch.manual_seed(42)
torch.cuda.manual_seed(42)
input_tensor = torch.tensor([[[[1.0]]]]) 
running_mean = torch.zeros(1)
running_var = torch.ones(1)
cpu_result = F.batch_norm(input_tensor, running_mean, running_var, eps=-1.0)
cuda_result = F.batch_norm(input_tensor.cuda(), running_mean.cuda(), running_var.cuda(), eps=-1.0)
print(cpu_result, cuda_result)
```

---

## Bug #10：tensorflow/tensorflow#102492

- **API**：`tf.raw_ops.NearestNeighbors`
- **Issue 链接**：https://github.com/tensorflow/tensorflow/issues/102492
- **影响版本**：TensorFlow 2.17.0
- **缺陷类别**：Incorrect result / ordinary crash（Crash）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：negative / `k=-1 (NearestNeighbors)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> Passing a negative integer value (e.g., k=-1) as the k parameter to tf.raw_ops.NearestNeighbors with valid points and centers tensors on Ubuntu 22.04 with Python 3.10 and CUDA 12.4. The crash occurs due to internal shape validation rejecting negative dimensions, leading to an Aborted (core dumped) error.

**最小复现代码（Minimal reproducer）：**

```python
import tensorflow as tf

points = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
centers = tf.constant([[0.0, 0.0], [5.0, 5.0]], dtype=tf.float32)
k = tf.constant(-1, dtype=tf.int64)
result = tf.raw_ops.NearestNeighbors(points=points, centers=centers, k=k, name='NearestNeighbors')
```

---

## Bug #11：tensorflow/tensorflow#104796

- **API**：`tf.raw_ops.ResourceApplyAdagradV2`
- **Issue 链接**：https://github.com/tensorflow/tensorflow/issues/104796
- **影响版本**：TensorFlow 2.17.0
- **缺陷类别**：Incorrect result / ordinary crash（Crash）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：dtype / `var float32 vs hyper float64 (AdagradV2)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> When calling tf.raw_ops.ResourceApplyAdagradV2 with resource variables (var, accum) of dtype float32 and hyperparameters (lr, epsilon, grad) of dtype float64. Occurs on GPU environments (e.g., NVIDIA RTX A6000, A100) and is reproducible in both CPU and GPU modes. The crash is triggered by a dtype mismatch during tensor validation in TensorFlow's core framework.

**最小复现代码（Minimal reproducer）：**

```python
import numpy as np
import tensorflow as tf

np.random.seed(0)
tf.random.set_seed(0)

var = tf.Variable(np.random.rand(3), dtype=tf.float32)
accum = tf.Variable(np.random.rand(3), dtype=tf.float32)
lr = tf.constant(0.01, dtype=tf.float32)
epsilon = tf.constant(1e-7, dtype=tf.float32)
grad = tf.constant(np.array([0.5, 0.3, 0.2]), dtype=tf.float32)
use_locking = False
update_slots = True
name = "test"

casted_lr = tf.cast(lr, dtype=tf.float64)
casted_epsilon = tf.cast(epsilon, dtype=tf.float64)
casted_grad = tf.cast(grad, dtype=tf.float64)

tf.raw_ops.ResourceApplyAdagradV2(
    var=var.handle,
    accum=accum.handle,
    lr=casted_lr,
    epsilon=casted_epsilon,
    grad=casted_grad,
    use_locking=use_locking,
    update_slots=update_slots,
    name=name
)
```

---

## Bug #12：pytorch/pytorch#161769

- **API**：`torch.linalg.matrix_rank`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/161769
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Incorrect result / ordinary crash（Inconsistent Results）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：dtype/tolerance / `complex64 + float16 atol/rtol (matrix_rank)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> Input matrix A is a 3x3 complex64 tensor filled with ones, atol and rtol are both set to 0.0 as float16 tensors on the same device as A, hermitian=False. Bug occurs when comparing CPU (returns 1) vs GPU (returns 2) outputs.

**最小复现代码（Minimal reproducer）：**

```python
import torch
DEVICE = 'cpu'
device = DEVICE
torch.manual_seed(9223372036854775807)
A = torch.ones((3, 3), dtype=torch.complex64).to(device)
atol = torch.tensor(0.0, dtype=torch.float16).to(device)
rtol = torch.tensor(0.0, dtype=torch.float16).to(device)
hermitian = False
out = None
rank = torch.linalg.matrix_rank(A, atol=atol, rtol=rtol, hermitian=hermitian, out=out)
print(rank)
```

---

## Bug #13：pytorch/pytorch#175978

- **API**：`torch.nn.lstm_cell`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/175978
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Segfault / division-by-zero（Segfault）
- **开发者状态**：fixed
- **边界类型 / 取值**：cross-shape / `input batch 6 vs hidden batch 3 (lstm_cell)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> When input tensor is 2D (batched) with shape [6, 5] and hidden states hx and cx are 2D with shape [3, 3], causing a batch size mismatch (6 vs 3) without validation, leading to out-of-bounds memory access during fused GEMM operations.

**最小复现代码（Minimal reproducer）：**

```python
import torch 
input_size = 5
hidden_size = 3
input = torch.randn(6, input_size)
hx = torch.randn(3, hidden_size)
cx = torch.randn(3, hidden_size)
lstm = torch.nn.LSTMCell(input_size, hidden_size)
for i in range(6):
    (hx, cx) = lstm(input[i], (hx, cx))
    print(hx)
    print(cx)
```

---

## Bug #14：tensorflow/tensorflow#97672

- **API**：`tf.image.combined_non_max_suppression`
- **Issue 链接**：https://github.com/tensorflow/tensorflow/issues/97672
- **影响版本**：TensorFlow 2.17.0
- **缺陷类别**：Incorrect result / ordinary crash（Aborted）
- **开发者状态**：confirmed (pending fix)
- **边界类型 / 取值**：rank / `scores [2] vs required [2,3,2] (NMS)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=True）

**触发描述（Trigger）：**

> The scores tensor has shape [2] instead of the required [batch_size, num_boxes, num_classes] = [2, 3, 2]. This mismatch triggers a failed assertion in tensor_shape.cc:357 (d < dims()) leading to a core dump. The bug is triggered on CPU with TensorFlow 2.18.1 on Ubuntu 22.04. The input boxes tensor is correctly shaped as [2, 3, 2, 4].

**最小复现代码（Minimal reproducer）：**

```python
import tensorflow as tf
print(tf.__version__)
batch_size = 2
num_boxes = 3
num_classes = 2
boxes = tf.constant([[[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 0.5]], [[0.5, 0.5, 1.0, 1.0], [0.6, 0.6, 1.0, 1.0]], [[0.1, 0.1, 0.4, 0.4], [0.2, 0.2, 0.3, 0.3]]], [[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 0.5]], [[0.5, 0.5, 1.0, 1.0], [0.6, 0.6, 1.0, 1.0]], [[0.1, 0.1, 0.4, 0.4], [0.2, 0.2, 0.3, 0.3]]]], dtype=tf.float32)
scores = tf.constant([1, 1], dtype=tf.float32)  # Incorrect shape: [2] instead of [2, 3, 2]
max_output_size_per_class = 2
max_total_size = 3
iou_threshold = 0.5
score_threshold = -float('inf')
pad_per_class = False
clip_boxes = True
name = 'nms'
nmsed_boxes, nmsed_scores, nmsed_classes, valid_detections = tf.image.combined_non_max_suppression(boxes, scores, max_output_size_per_class, max_total_size, iou_threshold, score_threshold, pad_per_class, clip_boxes, name)
```

---

## Bug #15：pytorch/pytorch#166409

- **API**：`torch.polygamma`
- **Issue 链接**：https://github.com/pytorch/pytorch/issues/166409
- **影响版本**：PyTorch 2.6.0
- **缺陷类别**：Incorrect result / ordinary crash（Inconsistent Results）
- **开发者状态**：fixed
- **边界类型 / 取值**：high-order / `order n=200 (polygamma)`
- **来源覆盖**：document=False，historical=True，LLM=True（doc 声明合法范围=False）

**触发描述（Trigger）：**

> Input tensor with values from -2.0 to 2.0, order n=200, on CUDA vs CPU devices. Results differ in NaN/Inf patterns between CPU and CUDA implementations, particularly at indices 1, 7, 8, and 9.

**最小复现代码（Minimal reproducer）：**

```python
DEVICE = 'cpu'
device = DEVICE
import torch
torch.manual_seed(42)
torch.cuda.manual_seed(42)
n = 200
input = torch.linspace(-2.0, 2.0, 10).to(device)
out = torch.empty_like(input).to(device)
result = torch.polygamma(n, input, out=out)
print(result)
```

