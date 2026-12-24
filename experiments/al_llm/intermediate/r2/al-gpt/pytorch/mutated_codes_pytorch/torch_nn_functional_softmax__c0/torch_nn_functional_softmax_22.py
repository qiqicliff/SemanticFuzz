import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=-1, dtype=torch.float64)
print(input_data)
print(output)
print(output.dtype)
print(output.sum(dim=-1))
assert output.dtype == torch.float64
assert torch.allclose(output.sum(dim=-1), torch.ones(1, dtype=torch.float64))
assert output.argmax(dim=-1).item() == 3
