import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

torch.nn.utils.clip_grad_value_(params, 1.0)

print(params[0].grad)

assert params[0].grad.max() <= 1.0
assert params[0].grad.min() >= -1.0
