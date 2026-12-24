import torch
import torch.optim as optim

parameter = torch.tensor(0.0, requires_grad=True)
optimizer = optim.SGD([parameter], lr=0.4)
lr_lambda = lambda epoch: 1.0 if epoch < 2 else 0.25
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
rates = []
for epoch in range(6):
    rates.append(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step()
assert rates[:2] == [0.4, 0.4]
assert all(abs(rate - 0.1) < 1e-8 for rate in rates[2:])
assert len(rates) == 6
assert scheduler.last_epoch == 6
assert optimizer.param_groups[0]["lr"] == 0.1
assert parameter.requires_grad
