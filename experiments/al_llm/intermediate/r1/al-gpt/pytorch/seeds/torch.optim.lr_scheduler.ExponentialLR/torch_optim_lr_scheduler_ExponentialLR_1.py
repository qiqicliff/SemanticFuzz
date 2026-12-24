import torch
import torch.optim as optim
model = torch.nn.Sequential(
    torch.nn.Linear(2, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 1)
)
optimizer = optim.SGD(model.parameters(), lr=0.2)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
inputs = torch.randn(6, 2)
targets = torch.randn(6, 1)
for epoch in range(3):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, [group["lr"] for group in optimizer.param_groups])
