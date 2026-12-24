import torch
import torch.nn.functional as F

input_data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 0.0], [1.0, 5.0]]])
output = F.softmax(input_data, dim=1)
print(input_data)
print(output)
print(output.shape)
print(output.sum(dim=1))
assert output.shape == (2, 2, 2)
assert torch.allclose(output.sum(dim=1), torch.ones(2, 2))
assert torch.all((output >= 0) & (output <= 1))
