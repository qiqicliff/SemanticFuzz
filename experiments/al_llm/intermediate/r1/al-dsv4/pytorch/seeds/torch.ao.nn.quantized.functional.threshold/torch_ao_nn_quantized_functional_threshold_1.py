import torch
import torch.ao.nn.quantized.functional

x = torch.randn(2, 6, dtype=torch.float32)
x_q = torch.quantize_per_tensor(x, scale=0.05, zero_point=0, dtype=torch.qint8)
output = torch.ao.nn.quantized.functional.threshold(x_q, threshold=0.2, value=0.0)
assert output.shape == x_q.shape
assert output.dtype == torch.qint8
assert output.q_scale() == x_q.q_scale()
assert output.q_zero_point() == x_q.q_zero_point()
assert output.numel() == 12
assert isinstance(output, torch.Tensor)
