import torch
import torch.nn.functional as F
x = torch.tensor([[3.0, 1.0], [0.0, 4.0]])
y = F.softmax(x, dim=1, dtype=torch.float64)
assert y.dtype == torch.float64
assert y.shape == x.shape
assert torch.allclose(y.sum(dim=1), torch.ones(2, dtype=torch.float64))
print(y)
