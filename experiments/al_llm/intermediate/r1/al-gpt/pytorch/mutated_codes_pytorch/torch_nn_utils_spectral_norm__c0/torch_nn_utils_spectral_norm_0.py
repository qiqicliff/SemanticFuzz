import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(0)
module = nn.Conv2d(4, 8, 3, padding=1)
input_tensor = torch.randn(3, 4, 5, 6)
module = spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name="weight")
output = module(input_tensor)
assert output.shape == (3, 8, 5, 6)
assert hasattr(module, "weight_u")
assert hasattr(module, "weight_v")
assert torch.isfinite(output).all()
weight = module.weight.detach()
matrix = weight.reshape(weight.shape[0], -1)
largest = torch.linalg.svdvals(matrix)[0]
assert torch.isfinite(largest)
module.eval()
print(module(input_tensor).shape)
