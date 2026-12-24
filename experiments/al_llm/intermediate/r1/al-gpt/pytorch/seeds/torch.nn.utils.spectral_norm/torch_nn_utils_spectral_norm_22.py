import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(23)
module = nn.Conv3d(2, 5, 3, padding=1, bias=True)
spectral_norm(module, n_power_iterations=8, eps=1e-10, dim=0, name="weight")
x = torch.randn(2, 2, 7, 8, 9)
first = module(x)
second = module(x)
assert first.shape == (2, 5, 7, 8, 9)
assert torch.isfinite(second).all()
assert module.weight.shape == module.weight_orig.shape
matrix = module.weight.reshape(5, -1)
sigma = torch.linalg.matrix_norm(matrix, ord=2)
assert abs(sigma.item() - 1.0) < 0.15
assert module.weight_u.numel() == 5
assert module.weight_v.numel() == matrix.shape[1]
assert torch.isfinite(module.weight_orig).all()
