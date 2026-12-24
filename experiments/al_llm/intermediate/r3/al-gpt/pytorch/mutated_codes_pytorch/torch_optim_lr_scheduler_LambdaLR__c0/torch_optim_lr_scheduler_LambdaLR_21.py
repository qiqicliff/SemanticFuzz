import torch
import torch.optim as optim

params = [torch.tensor(3.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.3)
lr_lambda = [lambda epoch: 1.0 / (epoch + 1)]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
assert optimizer.param_groups[0]["lr"] == 0.3
assert scheduler.last_epoch == 0
params[0].grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert scheduler.last_epoch == 1
assert abs(optimizer.param_groups[0]["lr"] - 0.15) < 1e-8
params[0].grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-8
