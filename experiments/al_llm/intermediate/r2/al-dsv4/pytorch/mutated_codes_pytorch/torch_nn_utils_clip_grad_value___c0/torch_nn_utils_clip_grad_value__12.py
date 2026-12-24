import torch
import torch.nn as nn

params = [torch.randn(3, requires_grad=True), torch.randn(3, requires_grad=True)]
params[0].grad = torch.tensor([2.0, -3.0, 4.0])

torch.nn.utils.clip_grad_value_(params, 1.0)

assert params[0].grad.tolist() == [1.0, -1.0, 1.0]
assert params[1].grad is None


print(params[0].grad)
