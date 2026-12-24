import torch
import torch.nn as nn
import torch.fx

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

def forward_with_clip(x):
    torch.nn.utils.clip_grad_value_(x, 1.0)
    return x[0].sum()

try:
    traced = torch.fx.symbolic_trace(forward_with_clip)
    traced(params)
except Exception:
    pass
