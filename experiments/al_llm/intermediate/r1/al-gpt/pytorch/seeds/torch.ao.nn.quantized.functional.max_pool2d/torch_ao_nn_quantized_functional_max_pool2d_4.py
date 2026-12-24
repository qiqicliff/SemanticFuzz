import torch
import torch.ao.nn.quantized.functional as qf
x = torch.randn(1, 3, 10, 10, dtype=torch.float32)
x_q = torch.quantize_per_tensor(x, scale=0.1, zero_point=10, dtype=torch.qint8)
output = qf.max_pool2d(x_q, kernel_size=3, stride=1, padding=0, dilation=1, ceil_mode=False, return_indices=False)
assert output.dtype == torch.qint8
assert output.shape == torch.Size([1, 3, 8, 8])
assert output.is_quantized
assert output.q_scale() == x_q.q_scale()
assert output.q_zero_point() == x_q.q_zero_point()
