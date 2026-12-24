import torch
import torch.nn as nn

weight_tensor = torch.randn(8, 4, 3, 3)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(weight_tensor)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
print(module.weight_orig.shape)
print(module.weight_u.shape)
print(module.weight_v.shape)
input_tensor = torch.randn(3, 4, 5, 6)
out = module(input_tensor)
print(out.shape)
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
print('spectral norm applied')
