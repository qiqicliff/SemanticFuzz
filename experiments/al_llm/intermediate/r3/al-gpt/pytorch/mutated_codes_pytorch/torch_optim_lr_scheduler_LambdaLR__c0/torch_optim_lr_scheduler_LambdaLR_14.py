import torch
import torch.optim as optim

def schedule(epoch):
    if epoch < 3:
        return (epoch + 1) / 4
    return 1.0

param = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([param], lr=0.1)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)
assert abs(optimizer.param_groups[0]["lr"] - 0.025) < 1e-12
for _ in range(3):
    optimizer.step()
    scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
assert scheduler.last_epoch == 3
print(optimizer.param_groups[0]["lr"])
