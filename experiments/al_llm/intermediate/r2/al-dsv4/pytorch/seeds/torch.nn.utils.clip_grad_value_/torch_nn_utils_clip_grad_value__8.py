import torch
import torch.nn as nn

p = torch.tensor([1.0, -3.0, 5.0], requires_grad=True)
p.grad = torch.tensor([0.5, -4.0, 6.0])
expected = torch.clamp(p.grad, -2.0, 2.0)
assert p.requires_grad
assert p.grad is not None
torch.nn.utils.clip_grad_value_([p], 2.0)
assert p.grad is not None
assert torch.equal(p.grad, expected)
assert p.grad.shape == expected.shape
print("exact clamp ok")
