import torch
import torch.nn as nn
params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5
torch.nn.utils.clip_grad_value_(params, -7.89645e+16)
assert all(torch.all(p.grad >= -1.0) and torch.all(p.grad <= 1.0) for p in
    params)
