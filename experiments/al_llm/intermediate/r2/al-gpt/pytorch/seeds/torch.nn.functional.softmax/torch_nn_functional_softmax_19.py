import torch
import torch.nn.functional as F

input_data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 1.0], [4.0, 3.0]]])
output = F.softmax(input_data, dim=2)
print(output)
print(output.sum(dim=2))
print(output[:, 0, :])
print(output[:, 1, :])
print(output.shape)
print(output.requires_grad)
