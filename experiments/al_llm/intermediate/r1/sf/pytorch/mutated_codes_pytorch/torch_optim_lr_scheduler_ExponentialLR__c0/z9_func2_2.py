import torch
import torch.optim as optim
import tempfile
import os

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)

initial_lr = optimizer.param_groups[0]['lr']
for _ in range(5):
    try:
        with tempfile.NamedTemporaryFile() as tmp:
            torch.save(optimizer.state_dict(), tmp.name)
            optimizer.load_state_dict(torch.load(tmp.name))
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
