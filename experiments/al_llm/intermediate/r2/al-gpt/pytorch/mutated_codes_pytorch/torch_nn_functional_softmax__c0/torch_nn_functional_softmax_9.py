import torch
import torch.nn.functional as F
x = torch.tensor([[0.0, 0.0], [1.0, 3.0], [-2.0, 2.0]])
y = F.softmax(x, dim=0)
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=0), torch.ones(2))
assert torch.all(y >= 0) and torch.all(y <= 1)
print(y)
