import torch
import torch.optim as optim

first = torch.tensor(1.0, requires_grad=True)
second = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([{"params": [first], "lr": 0.2}, {"params": [second], "lr": 0.1}])
functions = [lambda epoch: 0.5 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=functions, last_epoch=-1, verbose=False)
initial = [group["lr"] for group in optimizer.param_groups]
optimizer.step()
scheduler.step()
updated = [group["lr"] for group in optimizer.param_groups]
assert initial == [0.2, 0.1]
assert abs(updated[0] - 0.1) < 1e-8
assert abs(updated[1] - 0.08) < 1e-8
for epoch in range(3):
    optimizer.step()
    scheduler.step()
assert optimizer.param_groups[0]["lr"] < updated[0]
assert optimizer.param_groups[1]["lr"] < updated[1]
assert len(optimizer.param_groups) == 2
