import torch
import torch.optim as optim
first = torch.tensor(1.0, requires_grad=True)
second = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([{"params": [first], "lr": 0.2}, {"params": [second], "lr": 0.4}], lr=0.1)
factors = [lambda epoch: 0.5 ** epoch, lambda epoch: 1.0 + 0.1 * epoch]
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factors)
observed = [tuple(group["lr"] for group in optimizer.param_groups)]
for epoch in range(1, 4):
    optimizer.zero_grad()
    first.grad = torch.ones_like(first)
    second.grad = torch.ones_like(second)
    optimizer.step()
    scheduler.step()
    observed.append(tuple(group["lr"] for group in optimizer.param_groups))
expected = [(0.2 * 0.5 ** epoch, 0.4 * (1.0 + 0.1 * epoch)) for epoch in range(4)]
assert all(abs(a - b) < 1e-10 for row, target in zip(observed, expected) for a, b in zip(row, target))
print(observed)
