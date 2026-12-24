import torch
import torch.nn as nn
params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5
before = [p.grad.clone() for p in params]
torch.nn.utils.clip_grad_value_(params, 1.0)
after = [p.grad.clone() for p in params]
for p in params:
    assert p.grad.abs().max().item() <= 1.0
assert not torch.equal(before[0], after[0])
print(params[0].grad.shape)
print("program1")
