import torch
import torch.nn.functional as F
input_data = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, -10.0]])
output = F.softmax(input_data, dim=1)
print(output)
assert output.shape == (2, 3)
assert torch.allclose(output[0], torch.full((3,), 1 / 3))
assert torch.allclose(output.sum(dim=1), torch.ones(2))
assert torch.all(output >= 0)
assert torch.all(output <= 1)
assert torch.isfinite(output).all()
print(output[1])
