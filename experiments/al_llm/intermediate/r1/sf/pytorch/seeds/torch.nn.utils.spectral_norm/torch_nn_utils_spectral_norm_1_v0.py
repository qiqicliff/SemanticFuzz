import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

assert module.weight.shape == (8, 4, 3, 3)
assert hasattr(module, 'weight_orig')
assert hasattr(module, 'weight_u')
assert module.weight_orig.dtype == torch.float32
assert module.weight_u.dtype == torch.float32
assert module.weight_orig.shape == module.weight.shape
assert module.weight_u.shape[0] == 8