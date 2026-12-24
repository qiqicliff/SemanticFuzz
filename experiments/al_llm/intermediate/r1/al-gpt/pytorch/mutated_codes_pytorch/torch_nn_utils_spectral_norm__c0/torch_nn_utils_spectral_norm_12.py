import torch
import torch.nn as nn
torch.manual_seed(0)
module = nn.Conv2d(4, 8, 3, padding=1)
before = module.weight.detach().clone()
wrapped = torch.nn.utils.spectral_norm(
    module, n_power_iterations=1, eps=1e-12, dim=0, name="weight")
assert wrapped is module
assert torch.equal(module.weight_orig, before)
assert hasattr(module, "weight_u")
inputs = torch.randn(2, 4, 12, 12)
outputs = wrapped(inputs)
assert outputs.shape == (2, 8, 12, 12)
assert torch.isfinite(outputs).all()
objective = outputs.square().mean()
objective.backward()
assert module.weight_orig.grad is not None
print(float(outputs.mean()))
