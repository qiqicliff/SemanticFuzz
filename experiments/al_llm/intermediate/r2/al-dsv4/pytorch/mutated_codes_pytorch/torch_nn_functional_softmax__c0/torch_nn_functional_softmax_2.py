import torch
import torch.nn.functional as F
input_data = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
output = F.softmax(input_data, dim=-1)
assert output.shape == input_data.shape
assert output.dtype == torch.float32
assert abs(output.sum().item() - 1.0) < 1e-6
print(output)
