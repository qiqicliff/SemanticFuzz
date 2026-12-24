import torch
import torch.nn.functional as F

input_data = torch.tensor([[0.0, 0.5], [-0.5, 1.5]])
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
assert output.shape == input_data.shape
assert output.dtype == input_data.dtype
assert torch.isfinite(output).all()
print(output)
