import torch
import torch.optim as optim
net = torch.nn.Linear(3, 2)
optimizer = optim.Adam(net.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=True, last_epoch=-1)
lr_start = optimizer.param_groups[0]["lr"]
for epoch in range(2):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(net(torch.randn(2, 3)), torch.randn(2, 2))
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, scheduler.get_last_lr())
print(scheduler.state_dict())
print(lr_start)
print("done")
