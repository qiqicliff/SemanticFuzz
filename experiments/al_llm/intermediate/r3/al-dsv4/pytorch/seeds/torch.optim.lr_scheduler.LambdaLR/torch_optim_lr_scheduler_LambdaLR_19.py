import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 1.0 / (1.0 + epoch)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lr_lambda,
    last_epoch=-1,
    verbose=False
)

for epoch in range(3):
    optimizer.step()
    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]
    print(f"epoch {epoch}: {current_lr:.4f}")
