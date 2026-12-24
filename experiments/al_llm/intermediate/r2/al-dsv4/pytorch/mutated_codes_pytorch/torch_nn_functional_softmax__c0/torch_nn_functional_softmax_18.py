import torch
import torch.nn.functional as F

x = torch.randn(2, 3, 4, dtype=torch.float32)
y = F.softmax(x, dim=-1, dtype=torch.float64)

assert y.dtype == torch.float64
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=-1), torch.ones(2, 3, dtype=torch.float64))
print("First slice:")
print(y[0])
