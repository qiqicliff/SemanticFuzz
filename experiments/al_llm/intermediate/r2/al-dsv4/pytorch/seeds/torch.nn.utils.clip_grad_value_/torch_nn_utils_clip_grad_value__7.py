import torch
import torch.nn as nn

params = [torch.randn(2, 3, requires_grad=True), torch.randn(4, requires_grad=True)]
for p in params:
    p.grad = torch.randn_like(p) * 2.0
old = [p.grad.clone() for p in params]
assert len(params) == 2
torch.nn.utils.clip_grad_value_(params, 0.0, foreach=False)
for i, p in enumerate(params):
    assert torch.all(p.grad == 0.0)
    assert not torch.equal(p.grad, old[i])
print("zero clip ok")
