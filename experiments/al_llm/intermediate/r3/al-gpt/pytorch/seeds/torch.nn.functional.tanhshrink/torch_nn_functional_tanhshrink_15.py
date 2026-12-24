import torch
import torch.nn.functional as F
x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.shape == x.shape
assert y.dtype == x.dtype
assert y[2].item() == 0.0
assert torch.isfinite(y).all()
assert torch.allclose(y, -F.tanhshrink(-x))
