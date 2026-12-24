import torch
import torch.optim as optim

params = [torch.tensor(4.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.05)
def warmup_then_decay(epoch):
    if epoch < 3:
        return (epoch + 1) / 3
    return 0.7 ** (epoch - 2)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_then_decay, last_epoch=-1, verbose=False)
for epoch in range(6):
    optimizer.zero_grad()
    params[0].grad = torch.tensor(0.25)
    optimizer.step()
    scheduler.step()
    print(epoch, optimizer.param_groups[0]["lr"])
