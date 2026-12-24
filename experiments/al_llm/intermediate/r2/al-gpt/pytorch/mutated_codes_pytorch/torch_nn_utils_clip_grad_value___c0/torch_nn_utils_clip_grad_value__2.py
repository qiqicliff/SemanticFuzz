import torch
from torch.nn.utils import clip_grad_value_
p = torch.randn(4, requires_grad=True)
p.grad = torch.tensor([-3.0, -1.0, 0.25, 2.0])
old_grad = p.grad
expected = torch.clamp(old_grad, -0.75, 0.75)
result = clip_grad_value_([p], 0.75, foreach=False)
print(result)
print(p.grad)
print(result is None)
print(p.grad is old_grad)
print(torch.equal(p.grad, expected))
print(p.grad.requires_grad)
