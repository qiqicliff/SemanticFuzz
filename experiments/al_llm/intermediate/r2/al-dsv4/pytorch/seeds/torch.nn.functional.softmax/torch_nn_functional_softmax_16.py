import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)

assert output.shape == input_data.shape
expected = torch.exp(input_data) / torch.exp(input_data).sum(dim=1, keepdim=True)
assert torch.allclose(output, expected)
print(output)
print("Sums:", output.sum(dim=1))
