import torch
import torch.optim as optim

param = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([param], lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
rates = []
for epoch in range(4):
    rates.append(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step()
assert len(rates) == 4
assert rates[0] == 0.1
assert rates[1] < rates[0]
assert rates[2] < rates[1]
assert rates[3] < rates[2]
assert abs(rates[1] - 0.095) < 1e-8
assert abs(rates[2] - 0.09025) < 1e-8
