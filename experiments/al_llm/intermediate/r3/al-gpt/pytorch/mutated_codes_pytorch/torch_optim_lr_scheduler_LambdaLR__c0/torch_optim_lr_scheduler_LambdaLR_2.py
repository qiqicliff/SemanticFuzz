import torch
import torch.optim as optim
p = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([p], lr=0.2)
def decay(epoch):
    return 1.0 / (epoch + 1)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay)
assert abs(optimizer.param_groups[0]["lr"] - 0.2) < 1e-12
optimizer.zero_grad()
p.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
optimizer.zero_grad()
p.grad = torch.tensor(1.0)
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - (0.2 / 3.0)) < 1e-12
