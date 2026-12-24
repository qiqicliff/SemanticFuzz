import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_value_
model = nn.Linear(3, 2)
x = torch.randn(4, 3)
y = torch.randn(4, 2)
loss = ((model(x) - y) ** 2).mean()
loss.backward()
before = [p.grad.detach().clone() for p in model.parameters()]
clip_grad_value_(model.parameters(), 0.1)
after = [p.grad for p in model.parameters()]
print(max(g.abs().max().item() for g in before))
print(max(g.abs().max().item() for g in after))
