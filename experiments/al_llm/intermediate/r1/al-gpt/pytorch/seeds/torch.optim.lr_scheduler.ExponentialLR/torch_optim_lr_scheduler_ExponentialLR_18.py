import torch
import torch.optim as optim

model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
optimizer = optim.Adam(model.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer, gamma=0.8, verbose=False, last_epoch=-1
)
inputs = torch.randn(10, 2)
targets = torch.randn(10, 1)
for epoch in range(4):
    optimizer.zero_grad()
    output = model(inputs)
    loss = torch.nn.functional.mse_loss(output, targets)
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, loss.item(), scheduler.get_last_lr())
