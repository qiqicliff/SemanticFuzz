import torch
import torch.optim as optim

params1 = [torch.tensor(1.0, requires_grad=True)]
params2 = [torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD([
    {"params": params1, "lr": 0.1},
    {"params": params2, "lr": 0.2}
])
lr_lambda = [
    lambda epoch: 0.9 ** epoch,
    lambda epoch: 1.0
]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

for epoch in range(3):
    scheduler.step()
    print(epoch, [group["lr"] for group in optimizer.param_groups])
