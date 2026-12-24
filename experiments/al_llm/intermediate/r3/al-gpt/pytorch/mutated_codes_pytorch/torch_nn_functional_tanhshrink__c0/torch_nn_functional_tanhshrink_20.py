import torch
import torch.nn.functional as F

x = torch.linspace(-3, 3, steps=7)
y = F.tanhshrink(x)
assert torch.allclose(y, x - torch.tanh(x))
assert torch.allclose(y, -F.tanhshrink(-x))
assert torch.isfinite(y).all()
assert y[3].item() == 0.0
print(y)
