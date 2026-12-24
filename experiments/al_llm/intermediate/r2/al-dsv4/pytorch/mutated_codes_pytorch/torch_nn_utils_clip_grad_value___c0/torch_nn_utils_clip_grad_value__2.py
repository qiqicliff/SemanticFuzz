import torch
import torch.nn as nn
tensors = [torch.randn(2, 2, requires_grad=True) for _ in range(3)]
for i, t in enumerate(tensors):
    t.grad = torch.full((2, 2), float(i + 1))
torch.nn.utils.clip_grad_value_(tensors, 1.5, foreach=True)
for t in tensors:
    assert t.grad.abs().max().item() <= 1.5
assert tensors[0].grad[0, 0].item() == 1.0
assert tensors[2].grad[0, 0].item() == 1.5
print(len(tensors))
print(tensors[1].grad.shape)
print("program3")
