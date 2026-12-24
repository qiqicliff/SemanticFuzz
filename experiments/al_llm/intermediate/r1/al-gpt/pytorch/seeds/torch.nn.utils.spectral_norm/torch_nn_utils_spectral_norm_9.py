import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(1)
module = nn.Linear(12, 7, bias=False)
spectral_norm(module, n_power_iterations=3, eps=1e-10, dim=1, name="weight")
x = torch.randn(5, 12)
y = module(x)
assert y.shape == (5, 7)
assert torch.isfinite(y).all()
assert module.weight_orig.shape == (7, 12)
assert module.weight_u.shape == (12,)
assert module.weight_v.shape == (7,)
first_weight = module.weight.detach().clone()
y_again = module(x)
second_weight = module.weight.detach()
assert y_again.shape == y.shape
assert first_weight.shape == second_weight.shape
assert torch.isfinite(second_weight).all()
print("Linear spectral_norm test passed")
