import torch
import torch.nn as nn

p = torch.randn(2, 2, requires_grad=True)
p.grad = torch.full((2, 2), 3.0)
before = p.grad.clone()
assert p.requires_grad
torch.nn.utils.clip_grad_value_([p], 0.5)
assert p.grad.shape == before.shape
assert torch.all(p.grad <= 0.5)
assert torch.all(p.grad >= -0.5)
assert not torch.equal(p.grad, before)
print("single param clipped")
