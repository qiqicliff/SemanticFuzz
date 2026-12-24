import torch
import torch.optim as optim

params = [
    {"params": [torch.tensor(1.0, requires_grad=True)]},
    {"params": [torch.tensor(2.0, requires_grad=True)]},
]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = [
    lambda epoch: 0.1 * (epoch + 1),
    lambda epoch: 0.2 * (epoch + 1),
]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

for epoch in range(2):
    scheduler.step()
    print([group["lr"] for group in optimizer.param_groups])
assert len(scheduler.get_last_lr()) == 2
