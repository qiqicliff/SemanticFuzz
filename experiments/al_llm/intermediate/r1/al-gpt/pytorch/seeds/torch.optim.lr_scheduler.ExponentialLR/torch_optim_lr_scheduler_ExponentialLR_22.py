import torch
import torch.optim as optim
model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
optimizer = optim.Adam(model.parameters(), lr=0.03)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
initial_lr = optimizer.param_groups[0]["lr"]
assert abs(initial_lr - 0.03) < 1e-12
assert abs(optimizer.param_groups[0]["initial_lr"] - 0.03) < 1e-12
inputs = torch.ones(3, 2)
optimizer.zero_grad()
model(inputs).square().mean().backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.024) < 1e-12
assert scheduler.gamma == 0.8
print("Adam scheduler initialization and decay verified")
