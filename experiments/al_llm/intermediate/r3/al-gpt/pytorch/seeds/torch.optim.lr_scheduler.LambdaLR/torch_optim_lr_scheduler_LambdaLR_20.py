import torch
import torch.optim as optim

params = [torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.2)
lr_lambda = lambda epoch: 0.5 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
assert scheduler.last_epoch == 0
assert optimizer.param_groups[0]["lr"] == 0.2
params[0].grad = torch.tensor(0.5)
optimizer.step()
scheduler.step()
assert scheduler.last_epoch == 1
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-8
params[0].grad = torch.tensor(0.5)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.05) < 1e-8
assert scheduler.last_epoch == 2
