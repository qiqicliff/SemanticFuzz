import torch
import torch.nn as nn

torch.manual_seed(3)
input_tensor = torch.randn(8, 4, 3, 3)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor)
module = torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=1, name='weight')
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
out = module(torch.randn(2, 4, 7, 7))
print(module.weight_orig.shape)
print(module.weight.shape)
print(module.weight_u.shape)
print(module.weight_v.shape)
print(out.shape)
print(module.weight_orig.dtype)
