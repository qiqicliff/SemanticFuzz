import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.RMSprop(model.parameters(), lr=0.04)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
for epoch in range(3):
    inputs = torch.ones(5, 2)
    outputs = model(inputs)
    loss = outputs.square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(epoch, scheduler.get_last_lr())
    state = scheduler.state_dict()
    print(state["last_epoch"])
