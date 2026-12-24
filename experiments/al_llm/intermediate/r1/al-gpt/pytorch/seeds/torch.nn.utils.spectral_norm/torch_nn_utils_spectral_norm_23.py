import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(31)
module = nn.Conv1d(4, 7, 5, padding=2, bias=False)
spectral_norm(module, n_power_iterations=6, eps=1e-12, dim=2, name="weight")
input_tensor = torch.randn(3, 4, 16)
output = module(input_tensor)
for _ in range(10):
    output = module(input_tensor)
assert output.shape == (3, 7, 16)
assert torch.isfinite(output).all()
permuted = module.weight.permute(2, 0, 1).reshape(5, -1)
sigma = torch.linalg.matrix_norm(permuted, ord=2)
assert abs(sigma.item() - 1.0) < 0.15
original = module.weight_orig
with torch.no_grad():
    original.mul_(1.1)
refreshed = module(input_tensor)
assert refreshed.shape == output.shape
assert torch.isfinite(refreshed).all
