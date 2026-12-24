import torch
import torch.nn as nn
p = torch.randn(4, 4, requires_grad=True)
p.grad = torch.linspace(-2, 2, 16).reshape(4, 4)
original = p.grad.clone()
torch.nn.utils.clip_grad_value_(p, 1.0)
clipped = p.grad.clone()
assert clipped.min().item() >= -1.0
assert clipped.max().item() <= 1.0
assert torch.count_nonzero(clipped != original).item() > 0
print("min", clipped.min().item())
print("max", clipped.max().item())
print("program2")
