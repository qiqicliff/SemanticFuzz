import torch
import torch.nn as nn
torch.manual_seed(1)
module = nn.Linear(10, 6, bias=False)
module.weight.data.uniform_(-0.5, 0.5)
wrapped = torch.nn.utils.spectral_norm(
    module, n_power_iterations=3, eps=1e-6, dim=0)
assert wrapped is module
x = torch.randn(5, 10)
result = module(x)
assert result.shape == (5, 6)
assert hasattr(module, "weight_orig")
first_norm = torch.linalg.matrix_norm(module.weight.detach(), 2)
assert torch.isfinite(first_norm)
module.zero_grad()
result.sum().backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all()
print(float(first_norm))
