import torch
import torch.nn as nn
torch.manual_seed(0)
module = nn.Conv2d(4, 8, kernel_size=3, bias=False)
input_tensor = torch.randn(2, 4, 8, 8)
result = torch.nn.utils.spectral_norm(
    module,
    n_power_iterations=1,
    eps=1e-12,
    dim=0,
    name="weight",
)
output = result(input_tensor)
assert result is module
assert output.shape == (2, 8, 6, 6)
assert hasattr(module, "weight_u")
assert hasattr(module, "weight_orig")
assert torch.isfinite(output).all()
