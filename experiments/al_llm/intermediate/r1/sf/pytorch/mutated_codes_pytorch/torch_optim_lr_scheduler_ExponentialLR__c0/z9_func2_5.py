import torch
import torch.optim as optim

model = torch.nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)

initial_lr = optimizer.param_groups[0]['lr']
for _ in range(5):
    try:
        x = torch.randn(4, 2)
        norm = torch.linalg.norm(x, dim=1, keepdim=True)
        x_norm = x / (norm + 1e-8)
        x_clamped = torch.clamp(x_norm, -1.0, 1.0)
        y = model(x_clamped)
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
