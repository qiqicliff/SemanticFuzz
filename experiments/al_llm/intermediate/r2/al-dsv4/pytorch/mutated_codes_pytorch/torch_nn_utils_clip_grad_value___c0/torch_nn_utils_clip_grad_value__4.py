import torch
import torch.nn as nn

model = nn.Linear(3, 3)
params = list(model.parameters())
for p in params:
    p.grad = torch.randn_like(p) * 2.0
torch.nn.utils.clip_grad_value_(params, 1.0, foreach=False)
for p in params:
    print(p.grad.abs().max().item())
