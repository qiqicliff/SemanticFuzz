import torch
import torch.nn.functional as F
x = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
y = F.softmax(x, dim=1)
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=1), torch.ones(2))
assert torch.all(y >= 0) and torch.all(y <= 1)
print(y)
