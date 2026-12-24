import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
param = torch.nn.Parameter(torch.tensor([1.0]))
optimizer = optim.SGD([{"params": model.parameters(), "lr": 0.1}, {"params": [param], "lr": 0.01}], lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
initial_lrs = [group["lr"] for group in optimizer.param_groups]
for epoch in range(3):
    loss = torch.nn.functional.mse_loss(model(torch.randn(4, 2)), torch.randn(4, 1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print([group["lr"] for group in optimizer.param_groups])
print(scheduler.get_last_lr())
print(initial_lrs)
