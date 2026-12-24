import torch
import torch.nn.functional as F
x = torch.tensor([0.1, 0.25, 0.75, 1.5], dtype=torch.float32)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert torch.all(y >= 0)
assert torch.all(y <= x)
assert torch.isfinite(y).all()
print(y)
