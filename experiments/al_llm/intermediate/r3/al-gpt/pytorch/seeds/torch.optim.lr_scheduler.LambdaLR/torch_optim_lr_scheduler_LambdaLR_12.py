import torch
import torch.optim as optim

param = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([param], lr=0.1)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 0.95 ** epoch)
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
for _ in range(3):
    optimizer.zero_grad()
    param.grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
expected_lr = 0.1 * (0.95 ** 3)
actual_lr = optimizer.param_groups[0]["lr"]
assert abs(actual_lr - expected_lr) < 1e-12
assert scheduler.last_epoch == 3
print(actual_lr)
