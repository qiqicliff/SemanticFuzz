import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(13)
module = nn.ConvTranspose2d(3, 6, 3, padding=1, bias=False)
spectral_norm(module, n_power_iterations=8, eps=1e-10, dim=1, name="weight")
x = torch.randn(2, 3, 9, 9)
for _ in range(8):
    y = module(x)
assert y.shape == (2, 6, 9, 9)
assert torch.isfinite(y).all()
assert module.weight_orig.shape == (3, 6, 3, 3)
matrix = module.weight.permute(1, 0, 2, 3).reshape(6, -1)
sigma = torch.linalg.matrix_norm(matrix, ord=2)
assert abs(sigma.item() - 1.0) < 0.15
module.eval()
with torch.no_grad():
    result = module(x)
assert result.shape == y.shape
assert torch.isfinite(result).all()
