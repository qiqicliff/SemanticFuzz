import torch
import torch.nn as nn

torch.manual_seed(2)
input_tensor = torch.randn(7, 10)
module = nn.Linear(10, 7)
module.weight.data.copy_(input_tensor)
module = torch.nn.utils.spectral_norm(module, n_power_iterations=3, eps=1e-12, dim=0, name='weight')
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
out = module(torch.randn(4, 10))
print(module.weight_orig.shape)
print(module.weight.shape)
print(module.weight_u.shape)
print(module.weight_v.shape)
print(out.shape)
print(module.weight_orig.dtype)
