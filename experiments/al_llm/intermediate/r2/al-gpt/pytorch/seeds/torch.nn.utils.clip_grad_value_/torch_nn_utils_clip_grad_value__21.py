import torch
from torch.nn.utils import clip_grad_value_
params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3))]
params[0].grad = torch.tensor([-3.0, 0.25])
params[1].grad = torch.tensor([2.0, -0.5, 4.0])
grad_refs = [p.grad for p in params]
expected = [p.grad.clamp(-0.75, 0.75) for p in params]
result = clip_grad_value_(params, 0.75, foreach=True)
assert result is None
assert all(p.grad is g for p, g in zip(params, grad_refs))
assert torch.equal(params[0].grad, expected[0])
assert torch.equal(params[1].grad, expected[1])
assert torch.all(params[0].grad.abs() <= 0.75)
