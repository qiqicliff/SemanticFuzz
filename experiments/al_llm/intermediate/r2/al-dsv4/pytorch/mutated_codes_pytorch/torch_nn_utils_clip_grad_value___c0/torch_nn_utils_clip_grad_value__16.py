import torch
import torch.nn as nn

params = (torch.randn(3, requires_grad=True), torch.randn(3, requires_grad=True))
for p in params:
    p.grad = torch.randn(3) * 10.0

torch.nn.utils.clip_grad_value_(params, 0.1, foreach=False)

for p in params:
    assert p.grad.abs().max().item() <= 0.1
    assert (p.grad == p.grad.clamp(-0.1, 0.1)).all()
print("test4 passed")
