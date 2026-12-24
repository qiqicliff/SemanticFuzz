import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.5 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=2, verbose=False)

def compute_loss():
    return params[0] ** 2

for epoch in range(3):
    scheduler.step()
    print(epoch, optimizer.param_groups[0]["lr"])
    optimizer.zero_grad()
    loss = compute_loss()
    loss.backward()
    optimizer.step()
