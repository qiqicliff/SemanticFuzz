import torch
import torch.nn.functional as F
input_data = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
output = F.softmax(input_data, dim=-1, dtype=torch.float64)
print(output)
assert output.dtype == torch.float64
assert output.shape == input_data.shape
assert torch.allclose(output.sum(dim=-1), torch.ones(2, dtype=torch.float64))
assert torch.all(output >= 0)
assert torch.all(output <= 1)
assert torch.isfinite(output).all()
print(output.sum(dim=-1))
