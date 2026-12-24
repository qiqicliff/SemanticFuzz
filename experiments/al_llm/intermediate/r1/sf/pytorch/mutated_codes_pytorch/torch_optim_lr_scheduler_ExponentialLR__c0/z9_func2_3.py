import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)

initial_lr = optimizer.param_groups[0]['lr']
for _ in range(5):
    try:
        with torch.amp.autocast('cpu', dtype=torch.bfloat16):
            x = torch.randn(4, 2, dtype=torch.bfloat16)
            y = model(x)
    except Exception:
        pass
    try:
        optimizer.step()
    except Exception:
        pass
    try:
        scheduler.step()
    except Exception:
        pass
    current_lr = optimizer.param_groups[0]['lr']
    initial_lr = current_lr
