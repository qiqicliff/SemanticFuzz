import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]

optimizer = optim.SGD(params, lr=0.5)

lr_lambda = lambda epoch: 1.0 / (epoch + 1)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=2, verbose=True)

for epoch in range(3):
    optimizer.zero_grad()
    loss = params[0] * 2
    loss.backward()
    optimizer.step()

    scheduler.step()
    print(scheduler.get_last_lr())
