import torch
import torch.nn.functional as F

x = torch.tensor([0.1, 0.5, 1.0, 5.0])
y = F.tanhshrink(x)
assert torch.allclose(y, x - torch.tanh(x))
assert (y >= 0).all()
assert (y <= x).all()
assert y[0] < y[1] < y[2] < y[3]
assert torch.isfinite(y).all()
print(y)
