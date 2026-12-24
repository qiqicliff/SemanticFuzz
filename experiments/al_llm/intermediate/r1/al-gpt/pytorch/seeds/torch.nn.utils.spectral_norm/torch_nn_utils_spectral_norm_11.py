import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
torch.manual_seed(3)
module = nn.Embedding(20, 8)
spectral_norm(module, n_power_iterations=2, eps=1e-8, dim=0, name="weight")
indices = torch.tensor([[1, 4, 7], [2, 5, 9]])
output = module(indices)
assert output.shape == (2, 3, 8)
assert torch.isfinite(output).all()
assert hasattr(module, "weight_orig")
assert module.weight_orig.shape == (20, 8)
second_output = module(indices)
assert second_output.shape == output.shape
assert torch.isfinite(second_output).all()
assert len(module._forward_pre_hooks) == 1
print("Embedding spectral_norm test passed")
