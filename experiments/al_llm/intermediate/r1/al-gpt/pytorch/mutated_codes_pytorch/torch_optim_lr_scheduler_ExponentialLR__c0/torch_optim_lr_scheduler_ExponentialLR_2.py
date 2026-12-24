import torch
import torch.optim as optim
torch.manual_seed(7)
model = torch.nn.Linear(2, 1)
optimizer = optim.Adam(model.parameters(), lr=0.05)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, verbose=False, last_epoch=-1)
data = torch.randn(10, 2)
labels = torch.randn(10, 1)
learning_rates = []
for epoch in range(5):
    optimizer.zero_grad()
    output = model(data)
    loss = torch.nn.functional.mse_loss(output, labels)
    loss.backward()
    optimizer.step()
    scheduler.step()
    learning_rates.append(scheduler.get_last_lr()[0])
print(learning_rates)
