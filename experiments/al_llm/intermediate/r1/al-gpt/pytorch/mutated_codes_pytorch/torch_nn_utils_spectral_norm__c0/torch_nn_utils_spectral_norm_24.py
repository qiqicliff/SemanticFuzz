import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

torch.manual_seed(0)
module = nn.Conv2d(4, 8, kernel_size=3, padding=1)
module = spectral_norm(
    module,
    n_power_iterations=1,
    eps=1e-12,
    dim=0,
    name="weight",
)
input_tensor = torch.randn(3, 4, 5, 6)
output = module(input_tensor)
assert output.shape == (3, 8, 5, 6)
assert torch.isfinite(output).all()
assert hasattr(module, "weight_u") and hasattr(module, "weight_v")
output.square().mean().backward()
assert module.weight_orig.grad is not None
