import torch
import torch.optim as optim
model = torch.nn.Linear(4, 3)
optimizer = optim.SGD(model.parameters(), lr=0.2)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.7, verbose=False, last_epoch=2)
initial_lr = optimizer.param_groups[0]["lr"]
for epoch in range(2):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(torch.randn(5, 4)), torch.randn(5, 3))
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, optimizer.param_groups[0]["lr"])
print(scheduler.get_last_lr())
print("initial", initial_lr)
print("done")
