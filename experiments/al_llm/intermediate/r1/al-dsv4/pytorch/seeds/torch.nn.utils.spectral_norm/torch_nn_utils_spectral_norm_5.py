import torch
import torch.nn as nn

torch.manual_seed(1)
input_tensor = torch.randn(6, 5, 3)
module = nn.Conv1d(5, 6, 3)
module.weight.data.copy_(input_tensor)
module = torch.nn.utils.spectral_norm(module, n_power_iterations=2, eps=1e-10, dim=0, name='weight')
assert module.weight_orig.shape == (6, 5, 3)
assert module.weight_u.shape == (6,)
assert module.weight_v.shape == (15,)
out = module(torch.randn(2, 5, 10))
print(module.weight_orig.shape)
print(module.weight.shape)
print(module.weight_u.shape)
print(module.weight_v.shape)
print(out.shape)
print(module.weight_orig.dtype)
