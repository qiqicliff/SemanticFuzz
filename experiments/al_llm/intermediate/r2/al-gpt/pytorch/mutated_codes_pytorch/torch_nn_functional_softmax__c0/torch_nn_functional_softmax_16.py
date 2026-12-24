import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
output = F.softmax(input_data, dim=1)
print(output)
print(output.sum(dim=1))
print(output.min().item())
print(output.max().item())
print(output.shape)
