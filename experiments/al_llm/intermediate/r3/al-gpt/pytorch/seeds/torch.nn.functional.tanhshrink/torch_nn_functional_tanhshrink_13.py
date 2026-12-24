import torch
import torch.nn.functional as F
x = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.shape == x.shape
assert y.dtype == torch.float32
assert y[0, 1].item() == 0.0
assert torch.allclose(y, -F.tanhshrink(-x))
print(y)
