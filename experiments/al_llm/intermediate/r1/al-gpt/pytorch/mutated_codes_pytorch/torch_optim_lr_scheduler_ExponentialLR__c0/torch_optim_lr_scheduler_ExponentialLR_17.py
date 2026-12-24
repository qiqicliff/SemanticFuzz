import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD([
    {"params": [model.weight], "lr": 0.1},
    {"params": [model.bias], "lr": 0.02},
])
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer, gamma=0.95, verbose=False, last_epoch=-1
)
for epoch in range(3):
    optimizer.zero_grad()
    loss = model(torch.randn(4, 2)).pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, scheduler.get_last_lr())
