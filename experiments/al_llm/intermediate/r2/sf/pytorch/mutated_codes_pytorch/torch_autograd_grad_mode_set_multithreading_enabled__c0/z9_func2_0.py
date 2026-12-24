import torch
import torch.nn as nn

model = nn.Linear(3, 3)
x = torch.randn(3, 3, requires_grad=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

y = model(x)
y = torch.nn.functional.relu(y)
z = y.sum()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(True)
except Exception:
    pass

optimizer.zero_grad()
z.backward()
try:
    optimizer.step()
except Exception:
    pass

x.grad.zero_()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(False)
except Exception:
    pass

y2 = model(x)
y2 = torch.nn.functional.relu(y2)
z2 = y2.sum()
optimizer.zero_grad()
z2.backward()
try:
    optimizer.step()
except Exception:
    pass
