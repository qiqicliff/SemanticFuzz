import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
print("initial lr:", optimizer.param_groups[0]["lr"])
for epoch in range(5):
    target = torch.randn(4, 1)
    loss = (model(torch.randn(4, 2)) - target).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]
    print("epoch", epoch, "lr", current_lr)
print("done")
