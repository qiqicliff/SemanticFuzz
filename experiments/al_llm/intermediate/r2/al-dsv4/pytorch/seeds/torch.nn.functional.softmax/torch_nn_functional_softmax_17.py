import torch
import torch.nn.functional as F

x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
y = F.softmax(x, dim=0)

assert y.shape == x.shape
assert torch.allclose(y.sum(dim=0), torch.ones(2))
assert torch.all((y >= 0) & (y <= 1))
print("dim=0 softmax:")
print(y)
