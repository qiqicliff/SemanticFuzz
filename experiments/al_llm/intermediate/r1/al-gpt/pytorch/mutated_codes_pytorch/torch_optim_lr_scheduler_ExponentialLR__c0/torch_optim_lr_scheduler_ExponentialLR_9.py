import torch
import torch.optim as optim
model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
optimizer = optim.Adam(model.parameters(), lr=0.02)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=-1)
for epoch in range(4):
    x = torch.randn(8, 2)
    y = torch.randn(8, 1)
    optimizer.zero_grad()
    prediction = model(x)
    loss = (prediction - y).pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    rates = scheduler.get_last_lr()
    print(epoch, rates)
