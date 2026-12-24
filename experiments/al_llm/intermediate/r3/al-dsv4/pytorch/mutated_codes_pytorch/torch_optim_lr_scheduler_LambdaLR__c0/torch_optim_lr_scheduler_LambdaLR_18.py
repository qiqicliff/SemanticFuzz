import torch
import torch.optim as optim
params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)

def lr_lambda(epoch):
    return 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lr_lambda,
    last_epoch=-1,
    verbose=False
)

for epoch in range(3):
    optimizer.step()
    scheduler.step()
    print(scheduler.get_last_lr()[0])
