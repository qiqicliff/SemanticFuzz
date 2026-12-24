import torch
import torch.optim as optim

params1 = [torch.tensor(1.0, requires_grad=True)]
params2 = [torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD([{"params": params1, "lr": 0.1}, {"params": params2, "lr": 0.2}])
lambdas = [lambda epoch: 0.9 ** epoch, lambda epoch: 1.0]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas, last_epoch=-1, verbose=False)
print(optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"])
for epoch in range(3):
    optimizer.zero_grad()
    loss = params1[0] * params2[0]
    loss.backward()
    optimizer.step()
    scheduler.step()
    for group in optimizer.param_groups:
        print(group["lr"])
print('done')
