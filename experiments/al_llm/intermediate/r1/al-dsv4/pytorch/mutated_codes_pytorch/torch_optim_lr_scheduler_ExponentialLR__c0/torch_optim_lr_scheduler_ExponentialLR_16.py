import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
print("lr0", optimizer.param_groups[0]["lr"])
scheduler.step()
print("lr1", optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
print("lr2", optimizer.param_groups[0]["lr"])
scheduler.step()
print("lr3", optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
