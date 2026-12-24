import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.8 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=0, verbose=False)
print(scheduler.last_epoch)
print(optimizer.param_groups[0]["lr"])
for epoch in range(1, 4):
    scheduler.step(epoch)
    print(epoch, optimizer.param_groups[0]["lr"])
    optimizer.zero_grad()
    loss = params[0] * params[1]
    loss.backward()
    optimizer.step()
print(scheduler.last_epoch)
print('done')
