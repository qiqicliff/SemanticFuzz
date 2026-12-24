import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
class MatrixLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(7, 4))
    def forward(self, x):
        return x @ self.kernel.t()
torch.manual_seed(3)
module = MatrixLayer()
input_tensor = torch.randn(5, 4)
module = spectral_norm(module, n_power_iterations=1, eps=1e-5, dim=0, name="kernel")
output = module(input_tensor)
assert output.shape == (5, 7)
assert hasattr(module, "kernel_u")
assert torch.isfinite(output).all()
print(output.abs().mean().item())
