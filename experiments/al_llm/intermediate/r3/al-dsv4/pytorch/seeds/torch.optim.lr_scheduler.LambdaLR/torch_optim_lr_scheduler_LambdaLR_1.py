import torch
import torch.optim as optim

params1 = [torch.tensor(1.0, requires_grad=True)]
params2 = [torch.tensor(2.0, requires_grad=True)]

optimizer = optim.SGD([{"params": params1, "lr": 0.1}, {"params": params2, "lr": 0.2}])
lr_lambda = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

for epoch in range(3):
    optimizer.zero_grad()
    loss = params1[0] ** 2 + params2[0] ** 2
    loss.backward()
    optimizer.step()

    scheduler.step()
    print(scheduler.get_last_lr())
