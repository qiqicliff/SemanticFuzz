import torch
import torch.nn as nn
param = torch.nn.Parameter(torch.randn(3))
param.grad = torch.tensor([5.0, -5.0, 0.5])
before = param.grad.clone()
torch.nn.utils.clip_grad_value_([param], 2.0)
after = param.grad.clone()
expected = torch.tensor([2.0, -2.0, 0.5])
assert torch.equal(after, expected)
assert not torch.equal(before, after)
print("before", before.tolist())
print("after", after.tolist())
print("program4")
