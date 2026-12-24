import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_value_
torch.manual_seed(7)
model = nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 2))
inputs = torch.randn(6, 5)
targets = torch.randn(6, 2)
loss = ((model(inputs) - targets) ** 2).sum()
loss.backward()
grads_before = [p.grad.clone() for p in model.parameters()]
clip_grad_value_(model.parameters(), 0.2, foreach=True)
grads_after = [p.grad for p in model.parameters()]
print([g.abs().max().item() for g in grads_before])
print([g.abs().max().item() for g in grads_after])
print(all(torch.all(g.abs() <= 0.2) for g in grads_after))
