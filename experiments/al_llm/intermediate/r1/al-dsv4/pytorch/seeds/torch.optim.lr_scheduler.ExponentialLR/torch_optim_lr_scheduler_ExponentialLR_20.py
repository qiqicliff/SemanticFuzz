import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
initial_lr = optimizer.param_groups[0]['lr']
print("initial:", initial_lr)
for epoch in range(3):
    loss = model(torch.randn(2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    print(current_lr)
print("done")
