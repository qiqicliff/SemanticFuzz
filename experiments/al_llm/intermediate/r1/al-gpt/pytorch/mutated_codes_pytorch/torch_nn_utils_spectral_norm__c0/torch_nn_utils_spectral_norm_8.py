import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(0)
module = nn.Conv2d(4, 8, 3, padding=1)
spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name="weight")
x = torch.randn(3, 4, 5, 6)
y = module(x)
assert y.shape == (3, 8, 5, 6)
assert torch.isfinite(y).all()
assert hasattr(module, "weight_orig")
assert hasattr(module, "weight_u")
assert hasattr(module, "weight_v")
before = module.weight.detach().clone()
module(x)
after = module.weight.detach()
assert after.shape == before.shape
assert torch.isfinite(after).all()
assert len(module._forward_pre_hooks) == 1
print("Conv2d spectral_norm test passed")
