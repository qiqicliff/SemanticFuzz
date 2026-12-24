import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
initial_lr = optimizer.param_groups[0]["lr"]
assert abs(initial_lr - 0.1) < 1e-12
assert abs(optimizer.param_groups[0]["initial_lr"] - 0.1) < 1e-12
optimizer.zero_grad()
loss = model(torch.ones(1, 2)).sum()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.09) < 1e-12
assert abs(scheduler.base_lrs[0] - 0.1) < 1e-12
print("initial learning rate and exponential decay verified")
