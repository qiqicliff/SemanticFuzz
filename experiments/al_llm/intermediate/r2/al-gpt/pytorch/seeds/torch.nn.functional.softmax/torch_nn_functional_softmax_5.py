import torch
import torch.nn.functional as F
x = torch.tensor([[0., 0.], [1., -1.], [2., 2.]])
y = F.softmax(x, dim=0)
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=0), torch.ones(2))
assert torch.all((y >= 0) & (y <= 1))
print(y)
