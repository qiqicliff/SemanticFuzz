import torch
import torch.nn as nn

input_tensor = torch.randn(2, 3, 10, 10)
module = nn.Conv2d(3, 5, 3, padding=1)
module.weight.data.copy_(torch.randn(5, 3, 3, 3))

torch.nn.utils.spectral_norm(module, n_power_iterations=2, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print("output shape:", output.shape)
print("weight_orig shape:", module.weight_orig.shape)
print("weight shape:", module.weight.shape)

assert output.shape == (2, 5, 10, 10)
assert module.weight.shape == (5, 3, 3, 3)
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
