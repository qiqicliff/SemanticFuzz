import torch
import torch.nn as nn

params = [torch.randn(3, 3, requires_grad=True) for _ in range(2)]
for p in params:
    p.grad = torch.full_like(p, 2.5)
old = [p.grad.clone() for p in params]
torch.nn.utils.clip_grad_value_(params, 1.0, foreach=True)
for i, p in enumerate(params):
    assert torch.all(p.grad <= 1.0)
    assert torch.all(p.grad >= -1.0)
    assert not torch.equal(p.grad, old[i])
print("foreach clip ok")
