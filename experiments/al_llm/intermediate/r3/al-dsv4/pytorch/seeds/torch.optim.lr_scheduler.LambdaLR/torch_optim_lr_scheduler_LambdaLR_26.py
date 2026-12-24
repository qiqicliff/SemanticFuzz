import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.Adam(params, lr=0.01)
def lr_lambda(epoch):
    if epoch < 2:
        return 0.1
    return 1.0
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=True)
for epoch in range(4):
    optimizer.zero_grad()
    loss = params[0].sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, optimizer.param_groups[0]["lr"])
print('done')
