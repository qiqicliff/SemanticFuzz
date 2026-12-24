import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True, dtype=torch.float16)]
for p in params:
    p.grad = torch.randn(3, 3, dtype=torch.float16) * 2.5
torch.nn.utils.clip_grad_value_(params, 1.0)
assert all(torch.all(p.grad >= -1.0) and torch.all(p.grad <= 1.0) for p in params)
