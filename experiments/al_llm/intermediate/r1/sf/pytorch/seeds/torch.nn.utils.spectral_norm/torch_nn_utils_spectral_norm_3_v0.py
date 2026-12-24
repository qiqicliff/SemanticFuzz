import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

sn_module = torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

assert sn_module is module
assert hasattr(sn_module, 'weight_orig')
assert hasattr(sn_module, 'weight_u')
assert hasattr(sn_module, 'weight_v')
assert sn_module.weight.shape == module.weight.shape
assert sn_module.weight.dtype == module.weight.dtype