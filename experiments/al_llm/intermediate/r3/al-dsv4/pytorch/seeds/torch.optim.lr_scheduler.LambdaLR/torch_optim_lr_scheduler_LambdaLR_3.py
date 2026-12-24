import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.Adam(params, lr=0.01)

lr_lambda = lambda epoch: 2 ** (-epoch)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

for epoch in range(4):
    scheduler.step()
    lr = scheduler.get_last_lr()[0]
    print(f"{epoch}: {lr}")

    optimizer.zero_grad()
    loss = params[0] ** 2
    loss.backward()
    optimizer.step()
