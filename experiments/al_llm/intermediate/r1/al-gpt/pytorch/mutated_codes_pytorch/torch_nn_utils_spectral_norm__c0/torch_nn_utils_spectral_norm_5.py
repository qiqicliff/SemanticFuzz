import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(1)
module = nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=True)
spectral_norm(module, n_power_iterations=3, eps=1e-8, dim=1, name="weight")
assert tuple(module.weight.shape) == (8, 4, 3, 3)
assert module.weight_u.numel() == 4
assert module.weight_v.numel() == 72
x = torch.randn(2, 4, 6, 6)
output = module(x)
assert tuple(output.shape) == (2, 8, 6, 6)
assert torch.isfinite(output).all().item()
loss = output.abs().mean()
loss.backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all().item()
assert torch.isfinite(module.weight).all().item()
