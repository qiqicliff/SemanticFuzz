import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD([{"params": [model.weight], "lr": 0.2}, {"params": [model.bias], "lr": 0.05}], lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
rates = [group["lr"] for group in optimizer.param_groups]
assert rates == [0.2, 0.05]
assert scheduler.base_lrs == [0.2, 0.05]
optimizer.zero_grad()
model(torch.ones(1, 2)).sum().backward()
optimizer.step()
scheduler.step()
rates = [group["lr"] for group in optimizer.param_groups]
assert all(abs(actual - expected) < 1e-12 for actual, expected in zip(rates, [0.1, 0.025]))
assert scheduler.gamma == 0.5
print("multiple parameter-group rates verified")
