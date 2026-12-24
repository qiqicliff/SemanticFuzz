import torch
import torch.nn as nn
torch.manual_seed(2)
module = nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, output_padding=1, bias=False)
input_tensor = torch.randn(2, 4, 5, 5)
result = torch.nn.utils.spectral_norm(
    module,
    n_power_iterations=2,
    eps=1e-6,
    dim=1,
    name="weight",
)
output = result(input_tensor)
assert result is module
assert output.shape == (2, 6, 10, 10)
assert hasattr(module, "weight_u")
assert module.weight_u.numel() == 6
assert torch.isfinite(output).all()
