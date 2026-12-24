import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.ConvTranspose2d(4, 8, 3)
module.weight.data = torch.randn(4, 8, 3, 3)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print(output.shape)

assert module.weight_orig.shape == (4, 8, 3, 3)
assert module.weight.shape == (4, 8, 3, 3)

print(module.weight_orig.shape)
print(module.weight.shape)
print(output.shape)
