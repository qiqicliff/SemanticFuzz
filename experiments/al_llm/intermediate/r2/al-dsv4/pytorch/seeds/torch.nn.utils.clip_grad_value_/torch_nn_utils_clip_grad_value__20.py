import torch
import torch.nn as nn

params = [torch.nn.Parameter(torch.randn(2, 2)) for _ in range(2)]
for p in params:
    p.grad = torch.randn(2, 2) * 1.5

torch.nn.utils.clip_grad_value_(params, 0.0, foreach=True)

for p in params:
    assert p.grad.abs().sum().item() == 0.0

print([p.grad.tolist() for p in params])
