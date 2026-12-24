import torch
import torch.nn as nn

params = [torch.zeros(2, 2, requires_grad=True), torch.zeros(5, requires_grad=True)]
params[0].grad = torch.tensor([[1.5, -2.5], [0.5, -0.5]])
params[1].grad = torch.tensor([3.0, -4.0, 0.2, -0.2, 1.0])

torch.nn.utils.clip_grad_value_(params, 1.0, foreach=True)

assert torch.allclose(params[0].grad, torch.tensor([[1.0, -1.0], [0.5, -0.5]]))
assert torch.allclose(params[1].grad, torch.tensor([1.0, -1.0, 0.2, -0.2, 1.0]))
assert params[1].grad.abs().max().item() <= 1.0
print("test3 passed")
