import torch
import torch.nn.functional as F
x = torch.randn(2, 3, 4)
y = F.softmax(x, dim=2, _stacklevel=3)
print("Shape:", y.shape)
print("Slice sums:", y.sum(dim=2))
assert torch.allclose(y.sum(dim=2), torch.ones(2, 3))
assert torch.all((y >= 0) & (y <= 1))
print("Min:", y.min().item())
print(y)
