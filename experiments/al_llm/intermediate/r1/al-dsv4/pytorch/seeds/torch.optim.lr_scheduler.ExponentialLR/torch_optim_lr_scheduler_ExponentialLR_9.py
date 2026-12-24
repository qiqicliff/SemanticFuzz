import torch
import torch.optim as optim
model = torch.nn.Linear(3, 1)
optimizer = optim.Adam(model.parameters(), lr=0.01)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
data = torch.randn(2, 3)
for epoch in range(3):
    optimizer.zero_grad()
    output = model(data)
    loss = output.pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    lr = optimizer.param_groups[0]["lr"]
    print("epoch:", epoch, "lr:", lr)
print("final lr:", optimizer.param_groups[0]["lr"])
