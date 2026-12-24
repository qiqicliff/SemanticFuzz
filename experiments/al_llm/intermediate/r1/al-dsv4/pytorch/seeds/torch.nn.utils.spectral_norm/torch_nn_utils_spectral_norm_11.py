import torch
import torch.nn as nn

input_tensor = torch.randint(0, 10, (4, 5))
module = nn.Embedding(10, 8)
module.weight.data = torch.randn(10, 8)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

output = module(input_tensor)
print(output.shape)

assert module.weight_orig.shape == (10, 8)
assert module.weight.shape == (10, 8)

print(module.weight_orig)
print(module.weight)
print(output.shape)
