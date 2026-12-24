import torch
import torch.nn.functional as F
x = torch.tensor([[-2.0, 0.25, 1.5], [3.0, -0.75, 0.0]])
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.ndim == 2
assert y.shape == x.shape
assert torch.isfinite(y).all()
assert y[0, 0] < 0
assert y[0, 2] > 0
assert y[1, 2].item() == 0.0
