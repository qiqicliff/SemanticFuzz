import torch
import torch.optim as optim
p = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([p], lr=0.4)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: max(0.0, 1.0 - 0.25 * epoch))
assert abs(optimizer.param_groups[0]["lr"] - 0.4) < 1e-12
for _ in range(4):
    optimizer.zero_grad()
    p.grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
assert optimizer.param_groups[0]["lr"] == 0.0
assert scheduler.last_epoch == 4
optimizer.zero_grad()
p.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert optimizer.param_groups[0]["lr"] == 0.0
