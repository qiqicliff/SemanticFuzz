import torch
import torch.ao.nn.quantized.functional as qf

x = torch.randn(1, 3, 10, 10, dtype=torch.float32)
x_q = torch.quantize_per_tensor(x, scale=0.25, zero_point=-5, dtype=torch.qint8)
output = qf.max_pool2d(x_q, kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False, return_indices=False)
assert output.dtype == torch.qint8
assert output.shape == torch.Size([1, 3, 5, 5])
assert output.q_scale() == 0.25
assert output.q_zero_point() == -5
