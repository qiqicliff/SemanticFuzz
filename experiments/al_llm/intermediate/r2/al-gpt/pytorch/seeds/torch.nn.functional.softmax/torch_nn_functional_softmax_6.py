import torch
import torch.nn.functional as F
x = torch.tensor([1., 2., 3.])
y = F.softmax(x, dim=0)
assert y.shape == x.shape
assert torch.allclose(y.sum(), torch.tensor(1.))
assert torch.all(y > 0)
assert torch.all(y < 1)
print(y)
