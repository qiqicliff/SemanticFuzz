import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)
assert output.shape == input_data.shape
assert torch.allclose(output.sum(dim=1), torch.ones(2))
print(output)
print(output.sum(dim=1))
