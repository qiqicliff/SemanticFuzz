import torch
import torch.ao.nn.quantized.functional as qF
x = torch.tensor([[-2.0, -0.4, 0.0], [0.2, 1.0, 2.4]])
x_q = torch.quantize_per_tensor(x, scale=0.2, zero_point=5, dtype=torch.qint8)
threshold, value = 0.0, -1.2
output = qF.threshold(x_q, threshold=threshold, value=value)
assert output.shape == x_q.shape
assert output.dtype == torch.qint8
assert (output.q_scale(), output.q_zero_point()) == (x_q.q_scale(), x_q.q_zero_point())
source = x_q.dequantize()
expected = torch.quantize_per_tensor(torch.where(source > threshold, source, torch.full_like(source, value)), x_q.q_scale(), x_q.q_zero_point(), torch.qint8)
assert torch.equal(output.int_repr(), expected.int_repr())
