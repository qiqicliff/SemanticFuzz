import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

print("initial lr:", optimizer.param_groups[0]["lr"])
for epoch in range(3):
    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]
    print(f"epoch {epoch+1}: {current_lr:.6f}")
    for group in optimizer.param_groups:
        group["lr"] = current_lr

assert scheduler.last_epoch == 2
print("done")
