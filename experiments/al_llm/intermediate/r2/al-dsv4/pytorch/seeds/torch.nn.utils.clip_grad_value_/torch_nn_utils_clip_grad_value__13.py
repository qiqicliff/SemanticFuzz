import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True) for _ in range(2)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

torch.nn.utils.clip_grad_value_(params, 1.0, foreach=True)

for p in params:
    assert p.grad.abs().max().item() <= 1.0
    assert (p.grad == p.grad.clamp(-1.0, 1.0)).all()

print("test1 passed")
