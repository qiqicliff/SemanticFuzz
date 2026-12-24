import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
def lr_lambda(epoch):
    return 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)
initial_lr = optimizer.param_groups[0]["lr"]
print(initial_lr)
for epoch in range(1, 6):
    optimizer.zero_grad()
    loss = params[0] ** 2
    loss.backward()
    optimizer.step()
    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]
    print(f"epoch={epoch}, lr={current_lr:.6f}")
