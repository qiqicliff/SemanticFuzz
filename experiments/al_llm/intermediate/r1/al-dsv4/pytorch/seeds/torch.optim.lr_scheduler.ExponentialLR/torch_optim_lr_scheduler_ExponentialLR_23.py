import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8, verbose=False, last_epoch=5)
print("start")
for step in range(3):
    optimizer.zero_grad()
    output = model(torch.randn(2))
    output.backward()
    optimizer.step()
    scheduler.step()
    print(scheduler.get_last_lr())
print("end")
print("done")
