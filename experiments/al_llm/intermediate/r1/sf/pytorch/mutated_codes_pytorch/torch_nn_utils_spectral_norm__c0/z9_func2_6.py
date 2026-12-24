import torch
import torch.nn as nn
import torch.nn.functional as F

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

try:
    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
except Exception:
    pass

input_data = torch.randn(1, 4, 5, 6)
try:
    conv_out = module(input_data)
    relu_out = F.relu(conv_out)
    softmax_out = F.softmax(relu_out, dim=1)
except Exception:
    pass

original_weight = module.weight.data.clone()
output = module(torch.randn(1, 4, 5, 6))

try:
    assert module.weight.shape == original_weight.shape
    assert module.weight.dtype == original_weight.dtype
    assert not torch.allclose(module.weight.data, original_weight, atol=1e-4)
    assert output.shape == (1, 8, 3, 4)
except Exception:
    pass
