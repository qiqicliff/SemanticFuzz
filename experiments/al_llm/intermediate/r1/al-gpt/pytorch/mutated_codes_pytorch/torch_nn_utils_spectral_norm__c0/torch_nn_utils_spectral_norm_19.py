import torch
import torch.nn as nn
torch.manual_seed(3)
module = nn.Conv1d(3, 5, kernel_size=5, bias=True)
input_tensor = torch.randn(4, 3, 12)
result = torch.nn.utils.spectral_norm(
    module,
    n_power_iterations=1,
    eps=1e-5,
    dim=0,
    name="weight",
)
output = result(input_tensor)
assert result is module
assert output.shape == (4, 5, 8)
assert module.weight_orig.shape == module.weight.shape
assert module.weight_u.shape == (5,)
assert torch.isfinite(output).all() and torch.isfinite(module.weight).all()
