import torch
import torch.optim as optim
model = torch.nn.Linear(4, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=1.1,
    verbose=False,
    last_epoch=-1,
)
values = []
for _ in range(4):
    optimizer.step()
    scheduler.step()
    values.append(optimizer.param_groups[0]["lr"])
assert all(values[i] < values[i + 1] for i in range(3))
