import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.Adam(params, lr=0.01)
lr_lambda = lambda epoch: 1.0 / (epoch + 1)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lr_lambda,
    last_epoch=5,
    verbose=True,
)

for epoch in range(2):
    scheduler.step()
    print(f"epoch {epoch}: {scheduler.get_last_lr()}")

print("final lr:", optimizer.param_groups[0]["lr"])
