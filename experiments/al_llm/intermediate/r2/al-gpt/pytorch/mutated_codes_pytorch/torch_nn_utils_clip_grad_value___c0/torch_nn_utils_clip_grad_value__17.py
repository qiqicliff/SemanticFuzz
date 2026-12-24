import torch
from torch.nn.utils import clip_grad_value_
a = torch.nn.Parameter(torch.zeros(2))
b = torch.nn.Parameter(torch.zeros(2))
a.grad = torch.tensor([-0.8, 0.1])
b.grad = torch.tensor([0.4, -0.3])
a_ref = a.grad
b_ref = b.grad
clip_grad_value_([a, b], clip_value=0.25, foreach=True)
assert a.grad is a_ref
assert b.grad is b_ref
assert torch.equal(a.grad, torch.tensor([-0.25, 0.1]))
assert torch.equal(b.grad, torch.tensor([0.25, -0.25]))
