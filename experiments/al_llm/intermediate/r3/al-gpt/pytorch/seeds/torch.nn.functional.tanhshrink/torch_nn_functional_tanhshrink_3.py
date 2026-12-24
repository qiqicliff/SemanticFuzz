import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, -1.0], [2.0, -2.0]], requires_grad=True)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
assert output.shape == input_data.shape
output.sum().backward()
assert input_data.grad is not None
assert torch.isfinite(input_data.grad).all()
print(output)
