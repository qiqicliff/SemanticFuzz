import torch
import torch.nn as nn

parameters = [torch.randn(5, requires_grad=True) for _ in range(2)]
for p in parameters:
    p.grad = torch.randn(5) * 4.0

torch.nn.utils.clip_grad_value_(parameters, 1.5, foreach=False)

for p in parameters:
    assert p.grad.max() <= 1.5
    assert p.grad.min() >= -1.5

print("done")
