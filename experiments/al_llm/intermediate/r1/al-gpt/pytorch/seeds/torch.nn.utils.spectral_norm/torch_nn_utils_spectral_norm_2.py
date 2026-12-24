import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(2)
module = nn.Conv3d(3, 5, 3, padding=1, bias=False)
input_tensor = torch.randn(2, 3, 4, 4, 4)
module = spectral_norm(module, n_power_iterations=3, eps=1e-8, dim=0, name="weight")
first = module(input_tensor)
second = module(input_tensor)
assert first.shape == (2, 5, 4, 4, 4)
assert second.shape == first.shape
assert torch.isfinite(first).all() and torch.isfinite(second).all()
assert hasattr(module, "weight_orig")
matrix = module.weight.detach().reshape(5, -1)
singular_values = torch.linalg.svdvals(matrix)
assert singular_values[0] > 0
assert singular_values.numel() == 5
print(float(singular_values[0]))
