import torch
import torch.optim as optim
model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.5)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=1.1, verbose=False, last_epoch=-1)
print('start', optimizer.param_groups[0]['lr'])
for epoch in range(3):
    optimizer.zero_grad()
    loss = torch.mean(model(torch.randn(2)))
    loss.backward()
    optimizer.step()
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    print('epoch', epoch, 'lr', current_lr)
print('final', optimizer.param_groups[0]['lr'])
print('done')
