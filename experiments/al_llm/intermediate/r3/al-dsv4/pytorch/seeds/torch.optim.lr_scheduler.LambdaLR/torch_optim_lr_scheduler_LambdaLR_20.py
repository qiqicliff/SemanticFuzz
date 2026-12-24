import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

print(scheduler.get_last_lr())
optimizer.step()
scheduler.step()
print(scheduler.get_last_lr())
optimizer.step()
scheduler.step()
print(scheduler.get_last_lr())
optimizer.step()
scheduler.step()
print(scheduler.get_last_lr())
