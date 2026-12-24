import torch
import torch.nn as nn

weight_tensor = torch.randn(6, 3, 3, 3)
module = nn.Conv2d(3, 6, 3, padding=1)
module.weight.data.copy_(weight_tensor)

torch.nn.utils.spectral_norm(module, n_power_iterations=2, eps=1e-12, dim=0, name='weight')

print(module.weight_orig.size())
print(module.weight_u.size())
print(module.weight_v.size())
input_tensor = torch.randn(2, 3, 8, 8)
output = module(input_tensor)
print(output.size())
print(module.weight.size())
print(module.weight_orig.size())
print('forward completed')
