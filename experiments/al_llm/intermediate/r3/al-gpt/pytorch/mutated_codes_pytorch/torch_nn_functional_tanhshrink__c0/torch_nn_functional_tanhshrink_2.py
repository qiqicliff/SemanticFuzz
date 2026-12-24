import torch
import torch.nn.functional as F

input_data = torch.tensor([-3.0, -0.25, 0.25, 3.0], dtype=torch.float64)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
assert output.dtype == torch.float64
assert torch.allclose(output, -F.tanhshrink(-input_data))
assert torch.isfinite(output).all()
print(output)
