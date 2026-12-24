import torch
import torch.optim as optim
model = torch.nn.Linear(4, 2)
optimizer = optim.Adam(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
print("start")
for epoch in range(10):
    optimizer.zero_grad()
    output = model(torch.randn(8, 4))
    loss = output.sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]
    if epoch == 9:
        print("final lr:", current_lr)
