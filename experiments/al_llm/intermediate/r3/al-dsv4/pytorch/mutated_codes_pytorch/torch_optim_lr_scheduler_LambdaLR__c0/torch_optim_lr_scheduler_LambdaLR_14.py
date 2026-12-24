import torch
import torch.optim as optim

x = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([x], lr=0.1)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda epoch: 1.0 / (epoch + 1),
    last_epoch=-1,
    verbose=False
)
for epoch in range(4):
    loss = (x * 2.0).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, scheduler.get_last_lr())
