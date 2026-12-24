import torch
import torch.nn as nn

input_tensor = torch.randn(2, 4, 8, 8)
module = nn.Conv2d(4, 6, 3, padding=1)
module.weight.data.copy_(torch.randn(6, 4, 3, 3))

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=1, name='weight')

output = module(input_tensor)
print("output shape:", output.shape)
print("weight shape:", module.weight.shape)
print("weight_orig shape:", module.weight_orig.shape)

assert output.shape == (2, 6, 8, 8)
assert module.weight.shape == (6, 4, 3, 3)
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
