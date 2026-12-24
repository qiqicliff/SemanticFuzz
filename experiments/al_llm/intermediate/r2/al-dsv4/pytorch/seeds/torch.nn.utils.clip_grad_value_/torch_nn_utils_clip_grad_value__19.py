import torch
import torch.nn as nn

param = torch.nn.Parameter(torch.randn(4, 4))
param.grad = torch.randn(4, 4) * 5.0
original_grad = param.grad

torch.nn.utils.clip_grad_value_([param], 2.0, foreach=False)

assert param.grad is original_grad
assert original_grad.abs().max().item() <= 2.0

print(original_grad)
