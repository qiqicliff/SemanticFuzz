import torch
import torch.optim as optim
model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
optimizer = optim.SGD([{"params": model[0].parameters(), "lr": 0.25}, {"params": model[1].parameters(), "lr": 0.05}], lr=0.1)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
expected_lrs = [0.25, 0.05]
initial_lrs = scheduler.get_last_lr()
assert len(initial_lrs) == 2
assert initial_lrs == expected_lrs
assert [group["lr"] for group in optimizer.param_groups] == expected_lrs
assert scheduler.last_epoch == 0
inputs = torch.ones(2, 2)
optimizer.zero_grad()
loss = model(inputs).square().mean()
loss.backward()
optimizer.step()
scheduler.step()
assert all(abs(group["lr"] - base_lr * 0.8) < 1e-12 for group, base_lr in zip(optimizer.param_groups, expected_lrs))
