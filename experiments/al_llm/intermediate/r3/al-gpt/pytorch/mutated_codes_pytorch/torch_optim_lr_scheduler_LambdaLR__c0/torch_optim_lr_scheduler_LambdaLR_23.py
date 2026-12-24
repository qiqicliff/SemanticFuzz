import torch
import torch.optim as optim
parameter = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([parameter], lr=0.1)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 0.9 ** epoch)
observed = [optimizer.param_groups[0]["lr"]]
for epoch in range(1, 5):
    optimizer.zero_grad()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scheduler.step()
    observed.append(optimizer.param_groups[0]["lr"])
expected = [0.1 * (0.9 ** epoch) for epoch in range(5)]
assert all(abs(a - b) < 1e-10 for a, b in zip(observed, expected))
assert scheduler.last_epoch == 4
print(observed)
