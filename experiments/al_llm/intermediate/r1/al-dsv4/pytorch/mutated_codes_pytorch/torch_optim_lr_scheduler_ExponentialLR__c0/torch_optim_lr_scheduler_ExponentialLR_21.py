import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.Adam(model.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=True, last_epoch=0)
for _ in range(2):
    x = torch.randn(2)
    y = model(x)
    loss = y.sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    print(lr)
print("finished")
