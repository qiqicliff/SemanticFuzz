import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD([{"params": [params[0]], "lr": 0.2}, {"params": [params[1]], "lr": 0.4}])
lr_lambdas = [lambda epoch: 1.0 / (epoch + 1), lambda epoch: 0.5 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambdas, last_epoch=-1, verbose=False)
assert len(optimizer.param_groups) == 2
assert abs(optimizer.param_groups[0]["lr"] - 0.2) < 1e-8
assert abs(optimizer.param_groups[1]["lr"] - 0.4) < 1e-8
for epoch in range(3):
    optimizer.zero_grad()
    params[0].grad = torch.tensor(1.0)
    params[1].grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.05) < 1e-8
assert abs(optimizer.param_groups[1]["lr"] - 0.05) < 1e-8
assert scheduler.last_epoch == 3
print("LambdaLR per-group functions verified")
