import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
output = F.softmax(input_data, dim=0)
print(input_data)
print(output)
print(output.sum(dim=0))
assert output.shape == input_data.shape
assert torch.allclose(output.sum(dim=0), torch.ones(2, dtype=torch.float64))
assert torch.all(output >= 0)
