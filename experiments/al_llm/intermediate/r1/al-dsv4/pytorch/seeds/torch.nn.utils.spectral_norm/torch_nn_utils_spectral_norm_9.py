import torch
import torch.nn as nn

input_tensor = torch.randn(5, 10)
module = nn.Linear(10, 6)
module.weight.data = torch.randn(6, 10)

torch.nn.utils.spectral_norm(module, n_power_iterations=2, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print(output.shape)

assert module.weight_orig.shape == (6, 10)
assert module.weight.shape == (6, 10)

print(module.weight_orig)
print(module.weight)
print(output.sum().item())
