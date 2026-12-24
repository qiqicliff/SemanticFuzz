import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
gamma = 0.9
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
print(optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
print(optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
print(optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
print(optimizer.param_groups[0]["lr"])
