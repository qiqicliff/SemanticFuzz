import torch
import torch.optim as optim
model = torch.nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.3, momentum=0.9)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
assert optimizer.param_groups[0]["lr"] == 0.3
assert scheduler.get_last_lr() == [0.3]
optimizer.zero_grad()
prediction = model(torch.tensor([[2.0], [4.0]]))
loss = prediction.mean()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.24) < 1e-12
assert abs(scheduler.get_last_lr()[0] - 0.24) < 1e-12
assert scheduler.last_epoch == 1
print("Momentum scheduler learning rates verified")
