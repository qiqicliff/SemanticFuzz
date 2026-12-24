import torch
import torch.nn as nn
import torch.nn.functional as F

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

try:
    x = params[0]
    x = F.normalize(x, dim=1)
    x = torch.nn.functional.relu(x)
    x = F.avg_pool2d(x.view(1, 1, 3, 3), kernel_size=1)
    x.sum().backward()
    torch.nn.utils.clip_grad_value_(params, 1.0)
except Exception:
    pass
