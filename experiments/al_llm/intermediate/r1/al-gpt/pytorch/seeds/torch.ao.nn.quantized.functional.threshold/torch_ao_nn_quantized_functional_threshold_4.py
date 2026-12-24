import torch
import torch.ao.nn.quantized.functional as qF
x = torch.tensor([-1.0, 0.0, 0.5, 1.2, 0.4, -0.7], dtype=torch.float32)
x_q = torch.quantize_per_tensor(x, scale=0.1, zero_point=10, dtype=torch.qint8)
threshold, value = 0.5, -0.2
output = qF.threshold(x_q, threshold=threshold, value=value)
x_dequantized = x_q.dequantize()
expected = torch.where(x_dequantized > threshold, x_dequantized, torch.full_like(x_dequantized, value))
expected_q = torch.quantize_per_tensor(expected, scale=x_q.q_scale(), zero_point=x_q.q_zero_point(), dtype=x_q.dtype)
assert output.shape == x_q.shape and output.dtype == x_q.dtype
assert output.q_scale() == x_q.q_scale() and output.q_zero_point() == x_q.q_zero_point()
assert torch.equal(output.int_repr(), expected_q.int_repr())
