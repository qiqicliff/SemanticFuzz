import torch
import torch.nn as nn

torch.manual_seed(1)
module = nn.Conv2d(4, 8, 3)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

input_tensor = torch.randn(3, 4, 5, 6)
output = module(input_tensor)

print(output.shape)
print(module.weight_orig.shape)
print(module.weight.shape)
print(module.weight_orig is not module.weight)
print(module.weight_orig.requires_grad)
print(module.weight.requires_grad)
print(output.requires_grad)
