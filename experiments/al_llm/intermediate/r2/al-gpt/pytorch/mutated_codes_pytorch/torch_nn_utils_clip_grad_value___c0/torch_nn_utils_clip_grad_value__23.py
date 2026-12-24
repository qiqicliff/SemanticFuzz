import torch
from torch.nn.utils import clip_grad_value_
p = torch.nn.Parameter(torch.zeros(2, 2))
p.grad = torch.tensor([[-8.0, 0.25], [2.5, 6.0]])
grad_ref = p.grad
expected = p.grad.clamp(-2.5, 2.5)
clip_grad_value_([p], clip_value=2.5, foreach=False)
assert p.grad is grad_ref
assert torch.equal(p.grad, expected)
assert p.grad[0, 0].item() == -2.5
assert p.grad[0, 1].item() == 0.25
assert p.grad[1, 0].item() == 2.5
assert p.grad[1, 1].item() == 2.5
