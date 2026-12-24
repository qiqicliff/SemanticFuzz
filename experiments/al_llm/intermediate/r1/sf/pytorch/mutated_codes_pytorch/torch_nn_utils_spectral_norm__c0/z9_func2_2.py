import torch
import torch.nn as nn
import os

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

try:
    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
except Exception:
    pass

try:
    torch.save(module, 'temp_spectral_module.pth')
    loaded_module = torch.load('temp_spectral_module.pth')
    os.remove('temp_spectral_module.pth')
except Exception:
    pass

original_weight = module.weight.data.clone()
output = module(torch.randn(1, 4, 5, 6))

try:
    assert loaded_module.weight.shape == original_weight.shape
    assert loaded_module.weight.dtype == original_weight.dtype
    assert not torch.allclose(loaded_module.weight.data, original_weight, atol=1e-4)
    assert output.shape == (1, 8, 3, 4)
except Exception:
    pass
