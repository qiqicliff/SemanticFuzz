import torch
import torch.nn.functional as F
x = torch.tensor([0.1, -0.1, 5.0, -5.0], dtype=torch.float32)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.dtype == torch.float32
assert y.shape == x.shape
assert torch.isfinite(y).all()
assert torch.allclose(y[:2], -y[1::-1])
assert y[2] > 0
assert y[3] < 0
