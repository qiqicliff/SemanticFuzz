import torch
import torch.nn as nn

params = [torch.randn(2, 2, requires_grad=True), torch.randn(2, 2, requires_grad=True)]
for p in params:
    p.grad = torch.randn(2, 2) * 3.0

torch.nn.utils.clip_grad_value_(params, 0.5, foreach=True)

for p in params:
    assert p.grad.abs().max() <= 0.5

print([p.grad.tolist() for p in params])
