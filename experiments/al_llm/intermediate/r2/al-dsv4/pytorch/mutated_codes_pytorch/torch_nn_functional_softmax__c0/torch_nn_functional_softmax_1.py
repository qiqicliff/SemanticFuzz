import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
output = F.softmax(input_data, dim=0, dtype=torch.float64)
assert output.shape == input_data.shape
assert output.dtype == torch.float64
assert torch.allclose(output.sum(dim=0), torch.ones(2, dtype=torch.float64))
print(output)
