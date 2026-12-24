import torch
import torch.optim as optim
model = torch.nn.Linear(3, 2)
optimizer = optim.Adam(model.parameters(), lr=0.02)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
assert optimizer.param_groups[0]["lr"] == 0.02
assert scheduler.get_last_lr() == [0.02]
optimizer.zero_grad()
inputs = torch.ones(4, 3)
loss = model(inputs).square().mean()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.01) < 1e-12
assert abs(scheduler.get_last_lr()[0] - 0.01) < 1e-12
assert scheduler.last_epoch == 1
print("Adam scheduler learning rates verified")
