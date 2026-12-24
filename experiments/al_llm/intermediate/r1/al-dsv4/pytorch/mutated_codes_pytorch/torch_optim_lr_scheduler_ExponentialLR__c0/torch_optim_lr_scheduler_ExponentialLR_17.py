import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD([
    {"params": model.parameters(), "lr": 0.1},
    {"params": [torch.nn.Parameter(torch.tensor([1.0]))], "lr": 0.2}
])
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
print(optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"])
scheduler.step()
print(optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"])
optimizer.step()
scheduler.step()
print(optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"])
scheduler.step()
