import torch
import torch.optim as optim
parameter = torch.tensor(3.0, requires_grad=True)
optimizer = optim.SGD([parameter], lr=0.3)
def schedule(epoch):
    return 1.0 if epoch < 2 else 0.25
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)
rates = [optimizer.param_groups[0]["lr"]]
for epoch in range(3):
    optimizer.zero_grad()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scheduler.step()
    rates.append(optimizer.param_groups[0]["lr"])
expected = [0.3, 0.3, 0.075, 0.075]
assert all(abs(a - b) < 1e-10 for a, b in zip(rates, expected))
assert scheduler.last_epoch == 3
print(rates)
