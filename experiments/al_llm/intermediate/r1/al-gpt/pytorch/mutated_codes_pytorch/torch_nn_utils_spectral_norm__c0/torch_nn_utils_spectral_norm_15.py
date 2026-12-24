import torch
import torch.nn as nn
class KernelLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(7, 4))
    def forward(self, x):
        return x @ self.kernel.t()
torch.manual_seed(3)
module = KernelLayer()
wrapped = torch.nn.utils.spectral_norm(
    module, n_power_iterations=1, eps=1e-12, dim=0, name="kernel")
assert wrapped is module
assert hasattr(module, "kernel_orig")
x = torch.randn(6, 4)
output = wrapped(x)
assert output.shape == (6, 7)
output.mean().backward()
assert module.kernel_orig.grad is not None
