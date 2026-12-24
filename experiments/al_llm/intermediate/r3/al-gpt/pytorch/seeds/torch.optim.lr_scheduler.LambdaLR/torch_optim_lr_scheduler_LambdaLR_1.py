import torch
import torch.optim as optim
p1 = torch.tensor(1.0, requires_grad=True)
p2 = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([{"params": [p1], "lr": 0.3}, {"params": [p2], "lr": 0.1}])
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[lambda epoch: 0.5 ** epoch, lambda epoch: 2.0 ** epoch])
assert abs(optimizer.param_groups[0]["lr"] - 0.3) < 1e-12
assert abs(optimizer.param_groups[1]["lr"] - 0.1) < 1e-12
optimizer.zero_grad()
p1.grad = torch.tensor(1.0)
p2.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.15) < 1e-12
assert abs(optimizer.param_groups[1]["lr"] - 0.2) < 1e-12
assert scheduler.last_epoch == 1
assert len(scheduler.get_last_lr()) == 2
print("ok")
