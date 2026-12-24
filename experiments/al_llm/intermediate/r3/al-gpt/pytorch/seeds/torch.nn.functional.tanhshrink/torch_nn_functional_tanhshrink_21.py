import torch
import torch.nn.functional as F

x = torch.tensor([[1.0, -1.0], [2.0, -2.0]], dtype=torch.float64)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.shape == (2, 2)
assert y.dtype == torch.float64
assert torch.allclose(y[0], -y[1])
print(y)
