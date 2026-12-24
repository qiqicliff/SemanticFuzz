import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data = torch.randn(8, 4, 3, 3)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print(output.shape)

assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight')

print(module.weight.shape)
print(torch.max(torch.abs(module.weight)))
print(output.mean())
