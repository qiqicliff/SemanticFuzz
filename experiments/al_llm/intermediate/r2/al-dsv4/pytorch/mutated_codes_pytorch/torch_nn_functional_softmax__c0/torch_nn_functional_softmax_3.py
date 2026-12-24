import torch
import torch.nn.functional as F
input_data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
output = F.softmax(input_data, dim=2)
assert output.shape == input_data.shape
assert torch.allclose(output.sum(dim=2), torch.ones(2, 2))
assert output.min() > 0.0
print(output)
