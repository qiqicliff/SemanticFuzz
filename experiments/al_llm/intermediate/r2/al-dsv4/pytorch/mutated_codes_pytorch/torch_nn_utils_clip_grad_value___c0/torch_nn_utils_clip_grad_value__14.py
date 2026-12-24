import torch
import torch.nn as nn

p = torch.randn(4, 4, requires_grad=True)
p.grad = torch.randn(4, 4) * 5.0
before = p.grad.clone()

torch.nn.utils.clip_grad_value_(p, 2.0, foreach=False)

assert p.grad.abs().max().item() <= 2.0
assert torch.allclose(before.clamp(-2.0, 2.0), p.grad)
assert p.grad is not before
print("test2 passed")
