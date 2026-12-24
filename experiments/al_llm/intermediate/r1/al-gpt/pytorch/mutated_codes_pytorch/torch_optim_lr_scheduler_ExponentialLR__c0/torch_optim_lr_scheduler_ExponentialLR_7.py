import torch
import torch.optim as optim
model = torch.nn.Linear(4, 2)
optimizer = optim.SGD(model.parameters(), lr=0.125, momentum=0.9)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
initial_lr = scheduler.get_last_lr()[0]
assert initial_lr == 0.125
assert optimizer.param_groups[0]["initial_lr"] == 0.125
assert scheduler.base_lrs == [0.125]
assert scheduler.last_epoch == 0
optimizer.zero_grad()
sample = torch.ones(3, 4)
output = model(sample)
output.square().mean().backward()
optimizer.step()
scheduler.step()
assert abs(scheduler.get_last_lr()[0] - 0.11875) < 1e-12
