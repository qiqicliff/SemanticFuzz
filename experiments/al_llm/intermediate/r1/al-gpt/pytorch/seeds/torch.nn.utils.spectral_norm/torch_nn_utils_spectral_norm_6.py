import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(2)
module = nn.ConvTranspose2d(4, 6, kernel_size=3, padding=1, bias=False)
spectral_norm(module, n_power_iterations=2, eps=1e-10, dim=1, name="weight")
assert module.weight_u.numel() == 6
assert module.weight_v.numel() == 36
x = torch.randn(2, 4, 7, 7)
output = module(x)
assert tuple(output.shape) == (2, 6, 7, 7)
assert torch.isfinite(output).all().item()
target = torch.randn_like(output)
loss = (output - target).square().mean()
loss.backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all().item()
assert module.bias is None
