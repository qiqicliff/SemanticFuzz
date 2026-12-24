import torch
import torch.optim as optim

params = [torch.tensor(4.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.4)
lr_lambda = lambda epoch: 1.0 if epoch < 2 else 0.25
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
assert optimizer.param_groups[0]["lr"] == 0.4
params[0].grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.4) < 1e-8
params[0].grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-8
assert scheduler.last_epoch == 2
