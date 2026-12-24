import torch
from torch.nn.utils import clip_grad_value_
p = torch.nn.Parameter(torch.zeros(2, 2))
p.grad = torch.tensor([[-2.0, -0.5], [0.75, 3.0]])
grad = p.grad
expected = torch.tensor([[-1.0, -0.5], [0.75, 1.0]])
clip_grad_value_([p], 1.0, foreach=False)
assert p.grad is grad
assert torch.equal(p.grad, expected)
assert p.grad.min().item() == -1.0
assert p.grad.max().item() == 1.0
assert torch.all(p.grad.abs() <= 1.0)
