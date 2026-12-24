import torch
import torch.nn as nn

input_tensor = torch.randn(4, 8, 3, 3)
module = nn.ConvTranspose2d(4, 8, 3)
module.weight.data.copy_(input_tensor)

torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=1, name='weight')

print(module.weight.shape)
print(module.weight_orig.shape)
print(torch.allclose(module.weight_orig, input_tensor))

assert module.weight.shape == (4, 8, 3, 3)
assert module.weight_orig.shape == (4, 8, 3, 3)
assert module.weight_orig is not module.weight
assert module.weight_orig.dtype == torch.float32
assert module.weight.dtype == torch.float32
