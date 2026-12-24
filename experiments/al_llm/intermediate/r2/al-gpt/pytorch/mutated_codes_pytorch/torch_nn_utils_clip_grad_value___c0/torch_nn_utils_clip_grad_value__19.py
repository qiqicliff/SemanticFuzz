import torch
from torch.nn.utils import clip_grad_value_
model = torch.nn.Linear(2, 1, bias=False)
p = model.weight
p.grad = torch.tensor([[0.2, -0.2]])
grad_ref = p.grad
clip_grad_value_(model.parameters(), clip_value=0.2, foreach=False)
assert p.grad is grad_ref
assert torch.equal(p.grad, torch.tensor([[0.2, -0.2]]))
assert p.grad[0, 0].item() == 0.2
assert p.grad[0, 1].item() == -0.2
assert torch.all(p.grad.abs() <= 0.2)
