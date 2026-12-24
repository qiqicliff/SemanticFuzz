import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.2)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=True, last_epoch=-1)
initial_lr = optimizer.param_groups[0]['lr']
print(initial_lr)
for epoch in range(3):
    optimizer.zero_grad()
    loss = model(torch.randn(2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(optimizer.param_groups[0]['lr'])
print(scheduler.get_last_lr())
print(scheduler.state_dict())
