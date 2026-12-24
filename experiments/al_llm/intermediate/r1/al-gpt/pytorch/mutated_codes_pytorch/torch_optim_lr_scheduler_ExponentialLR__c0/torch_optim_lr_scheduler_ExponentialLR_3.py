import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.RMSprop(model.parameters(), lr=0.03)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.7, verbose=False, last_epoch=-1)
history = []
for epoch in range(4):
    batch = torch.randn(8, 2)
    target = torch.randn(8, 1)
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(batch), target)
    loss.backward()
    optimizer.step()
    scheduler.step()
    history.append((epoch, loss.item(), scheduler.get_last_lr()[0]))
print(history)
