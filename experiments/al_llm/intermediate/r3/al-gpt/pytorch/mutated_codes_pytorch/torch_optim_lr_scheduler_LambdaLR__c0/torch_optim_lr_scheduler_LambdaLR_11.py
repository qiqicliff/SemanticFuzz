import torch
import torch.optim as optim
weight = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([weight], lr=0.5, momentum=0.9)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: 0.5 ** e, last_epoch=-1, verbose=False)
initial_lr = optimizer.param_groups[0]["lr"]
optimizer.zero_grad()
loss = (weight - 4.0) ** 2
loss.backward()
optimizer.step()
scheduler.step()
saved = scheduler.state_dict()
print("initial", initial_lr)
print("after_step", optimizer.param_groups[0]["lr"])
print("saved_epoch", saved["last_epoch"])
scheduler.load_state_dict(saved)
print("restored_epoch", scheduler.last_epoch)
print("restored_lr", scheduler.get_last_lr())
print("weight", weight.item())
