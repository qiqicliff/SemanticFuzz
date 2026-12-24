import torch
import torch.optim as optim
model = torch.nn.Linear(3, 2)
optimizer = optim.Adam(model.parameters(), lr=0.03)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
base_lr = optimizer.param_groups[0]["lr"]
assert scheduler.get_last_lr() == [base_lr]
assert scheduler.base_lrs == [base_lr]
assert scheduler.last_epoch == 0
optimizer.zero_grad()
inputs = torch.tensor([[1.0, 0.0, -1.0]])
loss = model(inputs).pow(2).mean()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(scheduler.get_last_lr()[0] - base_lr * 0.5) < 1e-12
