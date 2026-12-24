import torch
import torch.nn as nn

model = nn.Linear(8, 8)
x = torch.randn(16, 8)
target = torch.randn(16, 8)

torch.autograd.grad_mode.set_multithreading_enabled(True)
loss = (model(x) - target).pow(2).mean()
loss.backward()
print("grad norm:", model.weight.grad.norm())

model.zero_grad()
torch.autograd.grad_mode.set_multithreading_enabled(False)
loss = (model(x) - target).pow(2).mean()
loss.backward()
print("grad norm:", model.weight.grad.norm())

model.zero_grad()
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss = (model(x) - target).pow(2).mean()
loss.backward()
g1 = model.weight.grad.clone()

model.zero_grad()
torch.autograd.grad_mode.set_multithreading_enabled(False)
loss = (model(x) - target).pow(2).mean()
loss.backward()
g2 = model.weight.grad.clone()

print("same:", torch.allclose(g1, g2))
