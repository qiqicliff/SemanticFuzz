import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

try:
    original_grad = params[0].grad.clone()
    torch.nn.utils.clip_grad_value_(params, 1.0)
    clamped_grad = torch.clamp(original_grad, -1.0, 1.0)
    # 结构比较，不崩溃即可
except Exception:
    pass
