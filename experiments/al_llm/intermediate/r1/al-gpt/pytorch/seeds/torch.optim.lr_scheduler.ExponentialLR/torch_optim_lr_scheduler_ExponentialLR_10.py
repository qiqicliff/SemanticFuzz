import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD([{"params": [model.weight], "lr": 0.2}, {"params": [model.bias], "lr": 0.05}], momentum=0.9)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
for step in range(3):
    data = torch.randn(6, 2)
    target = torch.randn(6, 1)
    optimizer.zero_grad()
    loss = torch.nn.functional.l1_loss(model(data), target)
    loss.backward()
    optimizer.step()
    scheduler.step()
    rates = [group["lr"] for group in optimizer.param_groups]
    print(step, rates)
    assert len(rates) == 2
