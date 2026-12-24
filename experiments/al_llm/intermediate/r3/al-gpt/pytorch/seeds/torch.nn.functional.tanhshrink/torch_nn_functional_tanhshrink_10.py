import torch
import torch.nn.functional as F
x = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
y = F.tanhshrink(x)
assert y.shape == x.shape
assert torch.allclose(y, x - torch.tanh(x))
assert torch.allclose(F.tanhshrink(-x), -y)
assert y[0, 1].item() == 0.0
print(y)
