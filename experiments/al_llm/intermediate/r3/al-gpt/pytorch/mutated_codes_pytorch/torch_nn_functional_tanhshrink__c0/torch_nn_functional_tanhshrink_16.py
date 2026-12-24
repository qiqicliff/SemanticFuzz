import torch
import torch.nn.functional as F
x = torch.tensor([[0.0, 0.5], [-0.5, 2.0]], dtype=torch.float64)
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
assert y.shape == (2, 2)
assert y.dtype == torch.float64
assert y.device == x.device
assert y[0, 0].item() == 0.0
assert torch.isfinite(y).all()
