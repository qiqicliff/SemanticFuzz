import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)

initial_lr = optimizer.param_groups[0]['lr']
assert initial_lr == 0.1

scheduler.step()
new_lr = optimizer.param_groups[0]['lr']
assert new_lr == 0.1 * 0.9

scheduler.step()
new_lr = optimizer.param_groups[0]['lr']
assert new_lr == 0.1 * 0.9 * 0.9