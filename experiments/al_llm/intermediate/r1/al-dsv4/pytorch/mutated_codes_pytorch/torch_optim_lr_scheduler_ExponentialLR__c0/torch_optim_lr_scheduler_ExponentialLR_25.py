import torch
import torch.optim as optim
model = torch.nn.Linear(3, 1)
extra = torch.nn.Parameter(torch.tensor([1.0]))
optimizer = optim.SGD([{'params': model.parameters(), 'lr': 0.1}, {'params': [extra], 'lr': 0.2}], momentum=0.9)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5, verbose=False, last_epoch=-1)
for epoch in range(2):
    optimizer.zero_grad()
    loss = torch.sum(model(torch.randn(3))) + extra.sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    lrs = [group['lr'] for group in optimizer.param_groups]
    print(lrs)
print('final', [group['lr'] for group in optimizer.param_groups])
print('done')
