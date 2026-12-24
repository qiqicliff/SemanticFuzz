import torch
import torch.optim as optim
torch.manual_seed(0)
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
for epoch in range(4):
    optimizer.zero_grad()
    x = torch.randn(2)
    y = torch.randn(1)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(optimizer.param_groups[0]['lr'])
print(scheduler.get_last_lr())
