import torch
import torch.optim as optim

first = torch.tensor(1.0, requires_grad=True)
second = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([{"params": [first], "lr": 0.2}, {"params": [second], "lr": 0.4}], lr=0.1)
lambdas = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.5 ** epoch]
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)
assert abs(optimizer.param_groups[0]["lr"] - 0.2) < 1e-12
assert abs(optimizer.param_groups[1]["lr"] - 0.4) < 1e-12
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.18) < 1e-12
assert abs(optimizer.param_groups[1]["lr"] - 0.2) < 1e-12
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.162) < 1e-12
assert abs(optimizer.param_groups[1]["lr"] - 0.1) < 1e-12
print([group["lr"] for group in optimizer.param_groups])
