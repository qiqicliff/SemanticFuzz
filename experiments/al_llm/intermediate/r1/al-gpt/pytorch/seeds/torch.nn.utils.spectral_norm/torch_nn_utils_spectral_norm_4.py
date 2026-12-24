import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(0)
module = nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False)
original_shape = module.weight.shape
spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name="weight")
x = torch.randn(2, 4, 7, 7)
output = module(x)
assert tuple(output.shape) == (2, 8, 7, 7)
assert tuple(module.weight.shape) == tuple(original_shape)
assert torch.isfinite(output).all().item()
assert hasattr(module, "weight_orig")
assert hasattr(module, "weight_u")
assert hasattr(module, "weight_v")
output.square().mean().backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all().item()
