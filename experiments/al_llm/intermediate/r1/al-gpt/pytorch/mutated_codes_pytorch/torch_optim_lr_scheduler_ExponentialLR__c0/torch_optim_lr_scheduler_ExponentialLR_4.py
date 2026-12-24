import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
expected_lr = 0.1
initial_lr = scheduler.get_last_lr()[0]
assert initial_lr == expected_lr
assert optimizer.param_groups[0]["lr"] == expected_lr
assert scheduler.last_epoch == 0
optimizer.zero_grad()
prediction = model(torch.tensor([[1.0, -1.0]]))
loss = prediction.square().mean()
loss.backward()
optimizer.step()
scheduler.step()
assert abs(scheduler.get_last_lr()[0] - 0.09) < 1e-12
