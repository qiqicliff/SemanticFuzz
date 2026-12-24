import torch
from torch.nn.utils import clip_grad_value_
p1 = torch.randn(2, 3, requires_grad=True)
p2 = torch.randn(2, 3, requires_grad=True)
p3 = torch.randn(2, 3, requires_grad=True)
p1.grad = torch.tensor([[1.2, -0.8, 0.1], [0.6, -2.0, 0.3]])
p2.grad = torch.tensor([[-1.5, 0.2, 0.7], [0.4, -0.1, 2.5]])
params = [p1, p2, p3]
clip_grad_value_(params, 0.5, foreach=True)
print(p1.grad)
print(p2.grad)
print(p3.grad)
print(torch.all(p1.grad.abs() <= 0.5).item())
