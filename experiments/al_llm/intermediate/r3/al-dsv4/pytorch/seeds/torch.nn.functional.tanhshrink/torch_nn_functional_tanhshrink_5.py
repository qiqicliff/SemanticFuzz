import torch
import torch.nn.functional as F

input_data = torch.tensor([[[0.0, 1.0], [2.0, -1.0]], [[-2.0, 0.5], [3.0, -0.5]]])
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert output.shape == input_data.shape
assert torch.allclose(output, expected, atol=1e-6)
print(output)
print("max:", output.max().item())
print("min:", output.min().item())
