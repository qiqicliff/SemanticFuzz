import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
param = torch.nn.Parameter(torch.randn(1))
optimizer = optim.SGD([
    {"params": list(model.parameters()), "lr": 0.1},
    {"params": [param], "lr": 0.01}
])
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
for epoch in range(2):
    loss = model(torch.randn(1, 2)).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    lrs = [group["lr"] for group in optimizer.param_groups]
    print("epoch", epoch, "lrs", lrs)
print("done")
