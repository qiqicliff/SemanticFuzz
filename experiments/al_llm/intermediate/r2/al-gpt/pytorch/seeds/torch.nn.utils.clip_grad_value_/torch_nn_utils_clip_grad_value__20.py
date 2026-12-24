import torch
from torch.nn.utils import clip_grad_value_
p = torch.nn.Parameter(torch.zeros(2, 2))
p.grad = torch.tensor([[-2.5, 0.4], [1.2, 3.0]])
grad_ref = p.grad
expected = p.grad.clamp(-1.0, 1.0)
result = clip_grad_value_([p], 1.0)
assert result is None
assert p.grad is grad_ref
assert torch.equal(p.grad, expected)
assert p.grad.abs().max().item() <= 1.0
assert p.grad[0, 0].item() == -1.0
assert p.grad[1, 1].item() == 1.0
