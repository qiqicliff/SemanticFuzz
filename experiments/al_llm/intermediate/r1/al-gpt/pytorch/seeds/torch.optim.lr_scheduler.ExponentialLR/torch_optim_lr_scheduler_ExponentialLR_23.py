import torch
import torch.optim as optim
model = torch.nn.Linear(3, 1)
optimizer = optim.SGD(model.parameters(), lr=0.04, momentum=0.9)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
assert abs(optimizer.param_groups[0]["lr"] - 0.04) < 1e-12
assert abs(scheduler.base_lrs[0] - 0.04) < 1e-12
optimizer.zero_grad()
inputs = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]])
targets = torch.tensor([[1.0], [0.0]])
loss = torch.nn.functional.mse_loss(model(inputs), targets)
loss.backward()
optimizer.step()
scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - 0.038) < 1e-12
assert scheduler.gamma == 0.95
print("momentum SGD scheduler behavior verified")
