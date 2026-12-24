import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
assert optimizer.param_groups[0]["lr"] == 0.1
params[0].grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.095) < 1e-8
assert scheduler.last_epoch == 1
assert optimizer.param_groups[0]["lr"] < 0.1
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.095 ** 2 * 0.1) < 1e-8
assert scheduler.last_epoch == 2
assert callable(lr_lambda)
