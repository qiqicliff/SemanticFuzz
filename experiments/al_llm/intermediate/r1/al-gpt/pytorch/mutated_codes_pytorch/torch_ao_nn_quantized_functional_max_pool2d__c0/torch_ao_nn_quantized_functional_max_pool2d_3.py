import torch
import torch.ao.nn.quantized.functional as qf
x = torch.randn(1, 2, 8, 7)
x_q = torch.quantize_per_tensor(x, scale=0.15, zero_point=-3, dtype=torch.qint8)
output = qf.max_pool2d(x_q, kernel_size=2, stride=2, padding=0, dilation=2, ceil_mode=False, return_indices=False)
assert output.dtype == torch.qint8
assert output.shape == torch.Size([1, 2, 3, 3])
assert output.q_scale() == 0.15
assert output.q_zero_point() == -3
