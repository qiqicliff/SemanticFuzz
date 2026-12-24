import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.2)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
optimizer.step()
scheduler.step()
saved_scheduler = scheduler.state_dict()
saved_optimizer = optimizer.state_dict()
first = optimizer.param_groups[0]["lr"]
optimizer.step()
scheduler.step()
second = optimizer.param_groups[0]["lr"]
scheduler.load_state_dict(saved_scheduler)
optimizer.load_state_dict(saved_optimizer)
optimizer.step()
scheduler.step()
restored = optimizer.param_groups[0]["lr"]
assert abs(restored - second) < 1e-12
