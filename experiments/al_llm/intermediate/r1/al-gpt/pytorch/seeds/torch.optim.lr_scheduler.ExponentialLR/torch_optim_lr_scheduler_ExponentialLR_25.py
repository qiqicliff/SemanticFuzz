import torch
import torch.optim as optim
model = torch.nn.Linear(3, 2)
optimizer = optim.Adam(
    [
        {"params": [model.weight], "lr": 0.2},
        {"params": [model.bias], "lr": 0.05},
    ]
)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
before = [group["lr"] for group in optimizer.param_groups]
optimizer.step()
scheduler.step()
after = [group["lr"] for group in optimizer.param_groups]
assert abs(after[0] - before[0] * 0.5) < 1e-12
assert abs(after[1] - before[1] * 0.5) < 1e-12
