import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.5
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

print("before:", optimizer.param_groups[0]["lr"])
for epoch in range(4):
    optimizer.zero_grad()
    loss = params[0] * 2
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(f"step {epoch}: {optimizer.param_groups[0]['lr']}")

print("last_epoch:", scheduler.last_epoch)
