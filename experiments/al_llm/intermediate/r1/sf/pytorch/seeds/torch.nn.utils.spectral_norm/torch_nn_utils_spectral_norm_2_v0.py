import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

original_weight = module.weight.data.clone()
output = module(torch.randn(2, 4, 5, 6))

assert module.weight.data.shape == original_weight.shape
assert module.weight.data.dtype == original_weight.dtype
assert not torch.equal(module.weight.data, original_weight)
assert isinstance(module, nn.Module)