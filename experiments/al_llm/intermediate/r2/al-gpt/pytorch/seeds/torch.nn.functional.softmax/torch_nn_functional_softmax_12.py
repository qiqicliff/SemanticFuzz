import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)
print(output)
assert output.shape == input_data.shape
assert torch.allclose(output.sum(dim=1), torch.ones(2))
assert torch.all(output >= 0)
assert torch.all(output <= 1)
assert torch.isfinite(output).all()
print(output.sum(dim=1))
