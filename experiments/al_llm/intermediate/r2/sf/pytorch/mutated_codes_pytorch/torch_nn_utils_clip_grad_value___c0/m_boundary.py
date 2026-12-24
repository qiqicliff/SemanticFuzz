import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5
torch.nn.utils.clip_grad_value_(params, float('inf'))
assert all(torch.all(p.grad >= -float('inf')) and torch.all(p.grad <= float('inf')) for p in params)
