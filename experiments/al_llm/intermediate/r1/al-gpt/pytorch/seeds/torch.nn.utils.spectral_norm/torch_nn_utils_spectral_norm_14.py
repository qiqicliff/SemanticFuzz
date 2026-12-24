import torch
import torch.nn as nn
torch.manual_seed(2)
module = nn.ConvTranspose2d(3, 5, kernel_size=4, stride=2, padding=1)
wrapped = torch.nn.utils.spectral_norm(
    module, n_power_iterations=2, eps=1e-8, dim=1, name="weight")
assert wrapped is module
assert module.weight_orig.shape == (3, 5, 4, 4)
x = torch.randn(2, 3, 8, 8)
output = wrapped(x)
assert output.shape == (2, 5, 16, 16)
assert hasattr(module, "weight_v")
assert hasattr(module, "weight_u")
metric = output.abs().mean()
module.zero_grad()
metric.backward()
assert module.weight_orig.grad is not None
assert torch.isfinite(module.weight_orig.grad).all()
print(float(metric))
