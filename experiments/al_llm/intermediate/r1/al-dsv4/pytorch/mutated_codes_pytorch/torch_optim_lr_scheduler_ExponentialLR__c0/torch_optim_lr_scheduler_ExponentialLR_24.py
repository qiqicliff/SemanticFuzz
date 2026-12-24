import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)
print('initial', optimizer.param_groups[0]['lr'])
for epoch in range(3):
    optimizer.zero_grad()
    loss = torch.sum(model(torch.randn(2)))
    loss.backward()
    optimizer.step()
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    print('lr', lr)
print('final', optimizer.param_groups[0]['lr'])
print('done')
