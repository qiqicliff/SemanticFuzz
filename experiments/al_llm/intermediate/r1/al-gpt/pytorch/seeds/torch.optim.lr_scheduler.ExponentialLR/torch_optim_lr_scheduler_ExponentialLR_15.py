import torch
import torch.optim as optim
model = torch.nn.Linear(4, 1)
optimizer = optim.RMSprop(model.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
assert optimizer.param_groups[0]["lr"] == 0.05
assert scheduler.get_last_lr() == [0.05]
optimizer.zero_grad()
features = torch.arange(8, dtype=torch.float32).reshape(2, 4)
loss = model(features).abs().mean()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.0475) < 1e-12
assert abs(scheduler.get_last_lr()[0] - 0.0475) < 1e-12
assert scheduler.last_epoch == 1
print("RMSprop scheduler learning rates verified")
