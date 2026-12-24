import torch
import torch.optim as optim

params = [
    torch.tensor(1.0, requires_grad=True),
    torch.tensor(2.0, requires_grad=True)
]
optimizer = optim.SGD(params, lr=0.1)
lambdas = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambdas,
    last_epoch=-1,
    verbose=False
)
for epoch in range(3):
    scheduler.step()
    print(epoch, scheduler.get_last_lr())
