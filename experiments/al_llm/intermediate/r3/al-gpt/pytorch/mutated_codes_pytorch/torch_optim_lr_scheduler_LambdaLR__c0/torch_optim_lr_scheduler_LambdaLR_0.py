import torch
import torch.optim as optim
p = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([p], lr=0.2)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 0.5 ** epoch)
assert optimizer.param_groups[0]["lr"] == 0.2
optimizer.zero_grad()
p.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
optimizer.zero_grad()
p.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.05) < 1e-12
assert scheduler.last_epoch == 2
print("ok")
