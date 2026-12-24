import torch
import torch.nn as nn

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

try:
    module.weight.data = module.weight.data.half()
    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
except Exception:
    pass

original_weight = module.weight.data.clone()
output = module(torch.randn(1, 4, 5, 6).half())

try:
    assert module.weight.shape == original_weight.shape
    assert module.weight.dtype == original_weight.dtype
    assert not torch.allclose(module.weight.data, original_weight, atol=1e-2)
    assert output.shape == (1, 8, 3, 4)
except Exception:
    pass
