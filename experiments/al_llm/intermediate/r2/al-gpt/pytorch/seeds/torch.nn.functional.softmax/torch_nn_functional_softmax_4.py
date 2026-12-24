import torch
import torch.nn.functional as F
x = torch.tensor([[1., 2., 3.], [2., 3., 4.]])
y = F.softmax(x, dim=1)
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=1), torch.ones(2))
assert torch.all((y >= 0) & (y <= 1))
print(y)
