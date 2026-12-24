import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.RMSprop(model.parameters(), lr=0.08)
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer, gamma=0.85, verbose=False, last_epoch=-1
)
for epoch in range(4):
    optimizer.zero_grad()
    inputs = torch.ones(6, 2)
    loss = (model(inputs) - 1).pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    state = scheduler.state_dict()
    print(epoch, state["last_epoch"], scheduler.get_last_lr())
