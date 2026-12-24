import torch
import torch.nn.functional as F
x = torch.linspace(-2.0, 2.0, 9)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert torch.allclose(F.tanhshrink(-x), -y)
assert y[4].item() == 0.0
assert torch.isfinite(y).all()
assert y.numel() == 9
print(y)
