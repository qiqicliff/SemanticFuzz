import torch
import torch.optim as optim

params = [torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.2)
def decay(epoch):
    return 1.0 / (epoch + 1)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay, last_epoch=-1, verbose=False)
for epoch in range(5):
    optimizer.zero_grad()
    params[0].grad = torch.tensor(0.5)
    optimizer.step()
    scheduler.step()
    print(epoch, optimizer.param_groups[0]["lr"])
