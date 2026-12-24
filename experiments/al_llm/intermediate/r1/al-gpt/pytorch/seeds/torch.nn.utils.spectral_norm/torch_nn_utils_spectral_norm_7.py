import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(3)
module = nn.Conv3d(2, 4, kernel_size=3, padding=1)
spectral_norm(module, n_power_iterations=4, eps=1e-6, dim=0, name="weight")
x = torch.randn(1, 2, 4, 5, 6)
output = module(x)
assert tuple(output.shape) == (1, 4, 4, 5, 6)
assert torch.isfinite(output).all().item()
weight_matrix = module.weight.reshape(module.weight.shape[0], -1)
assert weight_matrix.shape == (4, 54)
assert torch.isfinite(weight_matrix).all().item()
output.mean().backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all().item()
assert module.weight_u.numel() == 4
assert module.weight_v.numel() == 54
