import torch
import torch.nn as nn

input_tensor = torch.randn(2, 3, 5, 6, 7)
module = nn.Conv3d(3, 4, 3)
module.weight.data.copy_(torch.randn(4, 3, 3, 3, 3))

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print("output shape:", output.shape)
print("weight shape:", module.weight.shape)
print("weight_orig shape:", module.weight_orig.shape)

assert output.shape == (2, 4, 3, 4, 5)
assert module.weight.shape == (4, 3, 3, 3, 3)
assert hasattr(module, 'weight_u')
assert hasattr(module, 'weight_v')
