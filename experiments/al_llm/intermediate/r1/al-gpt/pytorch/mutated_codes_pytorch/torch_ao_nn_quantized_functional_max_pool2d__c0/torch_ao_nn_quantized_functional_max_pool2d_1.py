import torch
import torch.ao.nn.quantized.functional as qf
x = torch.randn(2, 4, 12, 9)
x_q = torch.quantize_per_tensor(x, scale=0.2, zero_point=5, dtype=torch.qint8)
output = qf.max_pool2d(x_q, kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=True, return_indices=False)
assert output.dtype == torch.qint8
assert output.shape == torch.Size([2, 4, 6, 5])
assert output.q_scale() == 0.2
assert output.q_zero_point() == 5
