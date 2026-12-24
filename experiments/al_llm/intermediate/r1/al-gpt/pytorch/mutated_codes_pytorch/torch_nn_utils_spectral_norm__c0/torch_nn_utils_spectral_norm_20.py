import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(7)
module = nn.Conv2d(4, 8, 3, bias=False)
before = module.weight.detach().clone()
spectral_norm(module, n_power_iterations=5, eps=1e-12, dim=0, name="weight")
assert hasattr(module, "weight_orig")
assert module.weight_orig.shape == before.shape
x = torch.randn(2, 4, 12, 12)
for _ in range(12):
    y = module(x)
assert y.shape == (2, 8, 10, 10)
assert torch.isfinite(y).all()
matrix = module.weight.reshape(module.weight.shape[0], -1)
sigma = torch.linalg.matrix_norm(matrix, ord=2)
assert torch.isfinite(sigma)
assert abs(sigma.item() - 1.0) < 0.15
