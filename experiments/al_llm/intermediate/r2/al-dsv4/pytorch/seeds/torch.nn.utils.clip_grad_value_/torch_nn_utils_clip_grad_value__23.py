import torch
from torch.nn.utils import clip_grad_value_

param = torch.randn(4, 4, requires_grad=True)
param.grad = torch.randn(4, 4) * 5.0
before = param.grad.clone()

clip_grad_value_([param], 2.0)

assert param.grad.abs().max() <= 2.0
assert not torch.equal(param.grad, before)

print("in-place")
