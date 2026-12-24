import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)]
optimizer = optim.SGD([
    {'params': [params[0]], 'lr': 0.1},
    {'params': [params[1]], 'lr': 0.2}
], lr=0.1)
lr_lambda = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

print(scheduler.get_last_lr())
optimizer.step()
scheduler.step()
print(scheduler.get_last_lr())
optimizer.step()
scheduler.step()
print(scheduler.get_last_lr())
