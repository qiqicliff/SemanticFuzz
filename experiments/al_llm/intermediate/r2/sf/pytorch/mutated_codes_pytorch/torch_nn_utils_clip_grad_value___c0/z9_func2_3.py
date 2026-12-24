import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        torch.nn.utils.clip_grad_value_(params, 1.0)
except Exception:
    pass
