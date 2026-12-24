import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

optimizer = torch.optim.SGD(params, lr=0.01)

try:
    optimizer.zero_grad()
    torch.nn.utils.clip_grad_value_(params, 1.0)
    optimizer.step()
except Exception:
    pass
