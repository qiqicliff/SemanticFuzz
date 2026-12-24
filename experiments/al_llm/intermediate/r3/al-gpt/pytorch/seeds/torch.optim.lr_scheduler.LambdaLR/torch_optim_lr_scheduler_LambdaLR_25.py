import math
import torch
import torch.optim as optim
parameter = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([parameter], lr=0.08)
decay = lambda epoch: 0.5 * (1.0 + math.cos(math.pi * epoch / 4))
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay)
measured = [optimizer.param_groups[0]["lr"]]
for epoch in range(1, 5):
    optimizer.zero_grad()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scheduler.step()
    measured.append(optimizer.param_groups[0]["lr"])
expected = [0.08 * decay(epoch) for epoch in range(5)]
assert all(abs(a - b) < 1e-10 for a, b in zip(measured, expected))
assert scheduler.last_epoch == 4
print(measured)
