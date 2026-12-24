import torch
import torch.nn.functional as F

input_data = torch.tensor([[[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]], dtype=torch.float32)
output = F.softmax(input_data, dim=2)

assert output.shape == input_data.shape
assert output.dtype == input_data.dtype
assert torch.all(output >= 0) and torch.all(output <= 1)
assert torch.allclose(output.sum(dim=2), torch.tensor([[1.0, 1.0]]))
