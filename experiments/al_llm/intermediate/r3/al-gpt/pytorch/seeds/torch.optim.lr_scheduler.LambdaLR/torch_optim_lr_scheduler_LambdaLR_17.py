import torch
import torch.optim as optim

first = torch.tensor(1.0, requires_grad=True)
second = torch.tensor(3.0, requires_grad=True)
optimizer = optim.SGD([{"params": [first], "lr": 0.1}, {"params": [second], "lr": 0.3}])
lr_lambda = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
for epoch in range(3):
    optimizer.zero_grad()
    first.grad = torch.tensor(1.0)
    second.grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
    print([group["lr"] for group in optimizer.param_groups])
