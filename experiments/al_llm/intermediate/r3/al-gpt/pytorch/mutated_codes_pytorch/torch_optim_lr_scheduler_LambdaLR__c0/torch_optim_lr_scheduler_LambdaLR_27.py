import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
for epoch in range(4):
    optimizer.zero_grad()
    params[0].grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
    expected = 0.1 * (0.95 ** (epoch + 1))
    actual = optimizer.param_groups[0]["lr"]
    assert abs(actual - expected) < 1e-8
assert scheduler.last_epoch == 4
assert optimizer.param_groups[0]["lr"] < 0.1
print("LambdaLR single function verified")
