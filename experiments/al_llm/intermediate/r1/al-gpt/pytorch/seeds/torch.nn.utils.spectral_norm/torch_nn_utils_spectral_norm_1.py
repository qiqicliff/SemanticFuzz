import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(1)
module = nn.Linear(10, 6, bias=True)
input_tensor = torch.randn(4, 10)
module = spectral_norm(module, n_power_iterations=2, eps=1e-6, dim=0, name="weight")
module.train()
output = module(input_tensor)
assert output.shape == (4, 6)
assert torch.isfinite(output).all()
weight = module.weight.detach()
assert weight.shape == (6, 10)
norm = torch.linalg.svdvals(weight)[0]
assert torch.isfinite(norm)
output.sum().backward()
assert module.bias.grad is not None
print(float(norm))
