import torch
import torch.optim as optim
first = torch.tensor(1.0, requires_grad=True)
second = torch.tensor(2.0, requires_grad=True)
optimizer = optim.SGD([first, second], lr=0.2)
lr_lambdas = [lambda epoch: 0.9 ** epoch, lambda epoch: 0.8 ** epoch]
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambdas, last_epoch=-1, verbose=False)
print("initial", [group["lr"] for group in optimizer.param_groups])
for epoch in range(3):
    optimizer.zero_grad()
    loss = first ** 2 + second ** 2
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, [group["lr"] for group in optimizer.param_groups])
print("state", scheduler.state_dict())
