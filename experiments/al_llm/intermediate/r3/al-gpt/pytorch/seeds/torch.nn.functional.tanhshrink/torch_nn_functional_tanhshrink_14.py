import torch
import torch.nn.functional as F
x = torch.tensor([0.0, 0.1, 5.0, -5.0], dtype=torch.float32)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.shape == x.shape
assert y[0].item() == 0.0
assert y[1].abs() < x[1].abs()
assert y[2].item() > 4.0
assert torch.isfinite(y).all()
print(y)
