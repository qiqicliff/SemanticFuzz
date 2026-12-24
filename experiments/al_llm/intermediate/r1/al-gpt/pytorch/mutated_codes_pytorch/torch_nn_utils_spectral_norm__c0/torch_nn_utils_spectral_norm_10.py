import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
class CustomConv1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(6, 3, 3))
        self.bias = nn.Parameter(torch.zeros(6))
    def forward(self, x):
        return F.conv1d(x, self.kernel, self.bias, padding=1)
torch.manual_seed(2)
module = CustomConv1d()
spectral_norm(module, n_power_iterations=2, eps=1e-9, dim=0, name="kernel")
x = torch.randn(2, 3, 9)
y = module(x)
assert y.shape == (2, 6, 9)
assert torch.isfinite(y).all()
assert module.kernel_orig.shape == (6, 3, 3)
assert len(module._forward_pre_hooks) == 1
print("Custom Conv1d spectral_norm test passed")
