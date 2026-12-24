import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

initial_lr = optimizer.param_groups[0]['lr']
scheduler.step()
current_lr = optimizer.param_groups[0]['lr']

assert initial_lr == 0.1
assert current_lr == 0.1 * 0.95
assert isinstance(scheduler.get_last_lr()[0], float)
assert scheduler.get_last_lr()[0] > 0
assert scheduler.get_last_lr()[0] < 0.1