import torch
from torch.nn.utils import clip_grad_value_
p = torch.nn.Parameter(torch.zeros(3))
q = torch.nn.Parameter(torch.zeros(1))
p.grad = torch.tensor([-1.2, 0.0, 0.8])
q.grad = None
before = p.grad.clone()
clip_grad_value_([p, q], clip_value=0.5, foreach=False)
assert q.grad is None
assert torch.equal(before, torch.tensor([-1.2, 0.0, 0.8]))
assert torch.equal(p.grad, torch.tensor([-0.5, 0.0, 0.5]))
assert torch.all(p.grad.abs() <= 0.5)
assert p.grad[0].item() == -0.5
assert p.grad[2].item() == 0.5
