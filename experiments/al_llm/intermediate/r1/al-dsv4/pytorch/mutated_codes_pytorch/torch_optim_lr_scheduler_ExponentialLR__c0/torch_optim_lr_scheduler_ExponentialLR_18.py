import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=True, last_epoch=-1)
print("initial", optimizer.param_groups[0]["lr"])
for epoch in range(3):
    print("epoch", epoch, optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step()
print("after_loop", optimizer.param_groups[0]["lr"])
scheduler.step()
print("after_extra", optimizer.param_groups[0]["lr"])
optimizer.step()
scheduler.step()
