import torch
import torch.nn as nn
torch.manual_seed(1)
module = nn.Linear(16, 7, bias=True)
input_tensor = torch.randn(5, 16)
result = torch.nn.utils.spectral_norm(
    module,
    n_power_iterations=3,
    eps=1e-6,
    dim=0,
    name="weight",
)
output_first = result(input_tensor)
output_second = result(input_tensor)
assert result is module
assert output_first.shape == (5, 7)
assert output_second.shape == (5, 7)
assert torch.isfinite(output_first).all() and torch.isfinite(output_second).all()
