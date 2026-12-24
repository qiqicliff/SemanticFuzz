import torch
import torch.optim as optim
model = torch.nn.Linear(4, 2)
optimizer = optim.Adam(model.parameters(), lr=0.01)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1, verbose=False, last_epoch=0)
print('init', optimizer.param_groups[0]['lr'])
for epoch in range(2):
    optimizer.zero_grad()
    output = model(torch.randn(4))
    loss = output.sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(optimizer.param_groups[0]['lr'])
print('final', optimizer.param_groups[0]['lr'])
print('done')
