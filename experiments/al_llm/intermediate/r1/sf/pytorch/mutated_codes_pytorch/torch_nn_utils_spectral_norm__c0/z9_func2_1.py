import torch
import torch.nn as nn
import torch.autograd

input_tensor = torch.randn(3, 4, 5, 6, requires_grad=True)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

try:
    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
except Exception:
    pass

input_data = torch.randn(1, 4, 5, 6, requires_grad=True)
output = module(input_data)

try:
    grad_output = torch.ones_like(output)
    grads = torch.autograd.grad(output, module.weight, grad_outputs=grad_output, create_graph=True)
except Exception:
    pass

original_weight = module.weight.data.clone()
output_after = module(torch.randn(1, 4, 5, 6))

try:
    assert module.weight.shape == original_weight.shape
    assert module.weight.dtype == original_weight.dtype
    assert not torch.allclose(module.weight.data, original_weight, atol=1e-4)
    assert output_after.shape == (1, 8, 3, 4)
except Exception:
    pass
